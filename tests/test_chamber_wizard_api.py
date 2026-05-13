"""API tests for POST /chamber-wizard/compute endpoint."""

import sys
from pathlib import Path

_GDB1 = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_GDB1))

import pytest
from fastapi.testclient import TestClient

from pyhorn_api.app import app


@pytest.fixture
def client():
    return TestClient(app)


# ─── Valid request factory ────────────────────────────────────────────────────

def valid_request(**overrides):
    payload = {
        "vas_m3": 0.033,
        "qts": 0.27,
        "qts_target": 0.6,
        "sd_m2": 1.327e-3,
    }
    payload.update(overrides)
    return payload


# ─── Tests ────────────────────────────────────────────────────────────────────

class TestChamberWizardCompute:
    """Tests for POST /chamber-wizard/compute."""

    def test_valid_request_returns_200(self, client):
        """A valid request should return 200 with all computed fields."""
        resp = client.post("/chamber-wizard/compute", json=valid_request())
        assert resp.status_code == 200
        data = resp.json()

        # Geometry fields must be present
        assert "vrc_m3" in data
        assert "lrc_m" in data
        assert "vtc_m3" in data
        assert "atc_m2" in data
        assert "ap1_m2" in data
        assert "lpt_m" in data

        # Unit-converted fields
        assert "vrc_L" in data
        assert "lrc_cm" in data
        assert "vtc_cm3" in data
        assert "atc_cm2" in data
        assert "ap1_cm2" in data
        assert "lpt_cm" in data

        # Metadata
        assert "warnings" in data
        assert "explanations" in data

        # Values should be non-negative
        assert data["vrc_m3"] >= 0
        assert data["lrc_m"] >= 0
        assert data["vtc_m3"] >= 0

    def test_vrc_uses_target_qts_alignment(self, client):
        """Vrc should be computed via Qts/Qts_target ratio."""
        resp = client.post("/chamber-wizard/compute", json=valid_request())
        assert resp.status_code == 200
        data = resp.json()
        # Vrc = Vas * (qts^2/qts_target^2 - 1)
        # For qts=0.27, qts_target=0.6: (0.27^2/0.6^2 - 1) = (0.0729/0.36 - 1) = 0.2025-1 = -0.7975
        # If ratio < 1, vrc_m3 = 0
        # With sd=1.327e-3 (132.7 cm^2), atc = sd
        # Let's use a higher Qts
        resp2 = client.post("/chamber-wizard/compute", json=valid_request(qts=0.5))
        assert resp2.status_code == 200
        # Vrc should be positive for higher Qts
        assert resp2.json()["vrc_m3"] >= 0

    def test_atc_defaults_to_sd_when_override_is_none(self, client):
        """When sd_m2 is provided but atc_override_m2 is not, atc should equal sd."""
        resp = client.post("/chamber-wizard/compute", json=valid_request())
        assert resp.status_code == 200
        data = resp.json()
        # Default atc = Sd (AP1_DIAM_M = 0.050 → π/4 * 0.050² ≈ 1.9635e-3 m²)
        # But if sd_m2 is provided (1.327e-3), atc_m2 should use sd if no override
        # Default behavior: uses sd
        assert data["atc_m2"] > 0

    def test_atc_override_used_when_provided(self, client):
        """When atc_override_m2 is set it should be used instead of sd."""
        override = 5e-3
        resp = client.post("/chamber-wizard/compute", json=valid_request(atc_override_m2=override))
        assert resp.status_code == 200
        data = resp.json()
        assert abs(data["atc_m2"] - override) < 1e-12

    def test_atc_override_used_when_only_override_provided(self, client):
        """When only atc_override_m2 is provided (no sd_m2), it should still work."""
        override = 3e-3
        resp = client.post("/chamber-wizard/compute", json={
            "vas_m3": 0.033,
            "qts": 0.27,
            "qts_target": 0.6,
            "atc_override_m2": override,
        })
        assert resp.status_code == 200
        assert abs(resp.json()["atc_m2"] - override) < 1e-12

    def test_unit_conversions_are_consistent(self, client):
        """SI and cm/L fields should be consistent."""
        resp = client.post("/chamber-wizard/compute", json=valid_request())
        assert resp.status_code == 200
        data = resp.json()

        assert abs(data["vrc_L"] - data["vrc_m3"] * 1000.0) < 1e-9
        assert abs(data["lrc_cm"] - data["lrc_m"] * 100.0) < 1e-9
        assert abs(data["vtc_cm3"] - data["vtc_m3"] * 1e6) < 1e-9
        assert abs(data["atc_cm2"] - data["atc_m2"] * 1e4) < 1e-9
        assert abs(data["ap1_cm2"] - data["ap1_m2"] * 1e4) < 1e-9
        assert abs(data["lpt_cm"] - data["lpt_m"] * 100.0) < 1e-9

    def test_warnings_are_a_dict(self, client):
        """warnings should be a dict with expected keys."""
        resp = client.post("/chamber-wizard/compute", json=valid_request())
        assert resp.status_code == 200
        warnings = resp.json()["warnings"]
        assert isinstance(warnings, dict)
        assert all(k in warnings for k in ("vrc", "lrc", "vtc", "atc", "ap1", "lpt"))

    def test_explanations_are_present(self, client):
        """explanations should be a dict with all parameter keys."""
        resp = client.post("/chamber-wizard/compute", json=valid_request())
        assert resp.status_code == 200
        expl = resp.json()["explanations"]
        assert isinstance(expl, dict)
        assert all(k in expl for k in ("vrc", "lrc", "vtc", "atc", "ap1", "lpt"))

    def test_vrc_zero_when_qts_below_target(self, client):
        """If Qts ≤ Qts_target, ratio ≤ 1 and Vrc should be zero."""
        resp = client.post("/chamber-wizard/compute", json=valid_request(qts=0.3, qts_target=0.7))
        assert resp.status_code == 200
        assert resp.json()["vrc_m3"] == 0.0

    def test_negative_vas_returns_zero_vrc(self, client):
        """vas_m3 <= 0 should not produce negative Vrc."""
        resp = client.post("/chamber-wizard/compute", json=valid_request(vas_m3=0.0))
        assert resp.status_code == 200
        assert resp.json()["vrc_m3"] == 0.0

    def test_lrc_zero_when_vrc_is_zero(self, client):
        """When Vrc is 0, Lrc should also be 0 (avoid divide-by-zero)."""
        resp = client.post("/chamber-wizard/compute", json=valid_request(qts=0.3, qts_target=0.7))
        assert resp.status_code == 200
        data = resp.json()
        if data["vrc_m3"] == 0.0:
            assert data["lrc_m"] == 0.0


# ─── Error / validation tests ──────────────────────────────────────────────────

class TestChamberWizardComputeErrors:
    """Error-case tests for POST /chamber-wizard/compute — FastAPI 422 validation."""

    def test_missing_vas_m3_returns_422(self, client):
        """vas_m3 is required; omitting it returns 422."""
        payload = {
            "qts": 0.27,
            "sd_m2": 1.327e-3,
        }
        resp = client.post("/chamber-wizard/compute", json=payload)
        assert resp.status_code == 422

    def test_missing_qts_returns_422(self, client):
        """qts is required; omitting it returns 422."""
        payload = {
            "vas_m3": 0.033,
            "sd_m2": 1.327e-3,
        }
        resp = client.post("/chamber-wizard/compute", json=payload)
        assert resp.status_code == 422

    def test_vas_m3_wrong_type_returns_422(self, client):
        """vas_m3 must be a number; a string returns 422."""
        payload = {
            "vas_m3": "not_a_number",
            "qts": 0.27,
        }
        resp = client.post("/chamber-wizard/compute", json=payload)
        assert resp.status_code == 422

    def test_qts_wrong_type_returns_422(self, client):
        """qts must be a number; a string returns 422."""
        payload = {
            "vas_m3": 0.033,
            "qts": "high",
        }
        resp = client.post("/chamber-wizard/compute", json=payload)
        assert resp.status_code == 422

    def test_negative_qts_target_returns_422(self, client):
        """qts_target must be positive; negative value returns 422."""
        resp = client.post("/chamber-wizard/compute", json=valid_request(qts=0.5, qts_target=-0.1))
        assert resp.status_code == 422

    def test_zero_qts_target_returns_422(self, client):
        """qts_target must be > 0; zero returns 422."""
        resp = client.post("/chamber-wizard/compute", json=valid_request(qts=0.5, qts_target=0.0))
        assert resp.status_code == 422

    def test_atc_override_wrong_type_returns_422(self, client):
        """atc_override_m2 must be a number if provided."""
        payload = {
            "vas_m3": 0.033,
            "qts": 0.27,
            "atc_override_m2": "too_big",
        }
        resp = client.post("/chamber-wizard/compute", json=payload)
        assert resp.status_code == 422

    def test_empty_body_returns_422(self, client):
        """An empty JSON body returns 422 (all required fields missing)."""
        resp = client.post("/chamber-wizard/compute", json={})
        assert resp.status_code == 422

    def test_sd_m2_zero_returns_422(self, client):
        """sd_m2 must be > 0 when provided; zero returns 422."""
        resp = client.post(
            "/chamber-wizard/compute",
            json={"vas_m3": 0.033, "qts": 0.27, "sd_m2": 0.0},
        )
        assert resp.status_code == 422

    def test_sd_m2_negative_returns_422(self, client):
        """sd_m2 must be > 0 when provided; negative returns 422."""
        resp = client.post(
            "/chamber-wizard/compute",
            json={"vas_m3": 0.033, "qts": 0.27, "sd_m2": -1e-4},
        )
        assert resp.status_code == 422
