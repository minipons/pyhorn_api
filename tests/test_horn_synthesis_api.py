"""API tests for POST /horn-synthesis/compute endpoint."""

import sys
from pathlib import Path

import pytest

_GDB1 = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_GDB1))
sys.path.insert(0, str(_GDB1 / "pyhorn_api"))

from fastapi.testclient import TestClient
from pyhorn_api.app import app


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def valid_driver_spec():
    return {
        "fs": 43.0,
        "qts": 0.269,
        "vas": 2.22e-3,
        "sd": 1.327e-3,
    }


class TestHornSynthesisCompute:
    """Tests for POST /horn-synthesis/compute."""

    def test_with_drive_mode_returns_200(self, client, valid_driver_spec):
        """Valid 'with_drive' request returns 200 and geometry data."""
        resp = client.post("/horn-synthesis/compute", json={
            "driver": valid_driver_spec,
            "mode": "with_drive",
            "f_lower": 50.0,
            "f_upper": 5000.0,
            "target_qts": 0.65,
            "throat_fraction": 1.0,
            "expansion_ratio": 10.0,
            "profile_type": "hyperbolic",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["mode"] == "with_drive"
        assert "geometry" in data
        assert "chambers" in data
        assert "yaml_snippet" in data

    def test_from_specs_mode_returns_200(self, client):
        """'from_specs' mode works without a driver field."""
        resp = client.post("/horn-synthesis/compute", json={
            "mode": "from_specs",
            "f_lower": 50.0,
            "f_upper": 5000.0,
            "target_qts": 0.65,
            "throat_fraction": 1.0,
            "expansion_ratio": 10.0,
            "profile_type": "hyperbolic",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["mode"] == "from_specs"

    def test_from_specs_with_driver_override(self, client):
        """'from_specs' accepts a complete driver spec overriding FE166NV2 defaults."""
        resp = client.post("/horn-synthesis/compute", json={
            "driver": {
                "fs": 40.0,
                "qts": 0.269,
                "vas": 0.00222,
                "sd": 0.001327,
            },
            "mode": "from_specs",
            "f_lower": 50.0,
            "f_upper": 5000.0,
            "target_qts": 0.65,
            "throat_fraction": 1.0,
            "profile_type": "hyperbolic",
        })
        assert resp.status_code == 200
        data = resp.json()
        # cutoff = f_lower * 0.79 = 50 * 0.79 = 39.5 Hz
        assert 38 < data["geometry"]["cutoff_frequency_hz"] < 42

    def test_with_drive_requires_driver_field(self, client):
        """'with_drive' mode without driver field raises 422."""
        resp = client.post("/horn-synthesis/compute", json={
            "mode": "with_drive",
            "f_lower": 50.0,
            "f_upper": 5000.0,
            "target_qts": 0.65,
            "throat_fraction": 1.0,
            "profile_type": "hyperbolic",
        })
        assert resp.status_code == 422

    def test_geometry_contains_all_required_fields(self, client):
        """HornSynthesisGeometry response contains all expected fields."""
        resp = client.post("/horn-synthesis/compute", json={
            "mode": "from_specs",
            "f_lower": 50.0,
            "f_upper": 5000.0,
            "target_qts": 0.65,
            "throat_fraction": 1.0,
            "profile_type": "hyperbolic",
        })
        assert resp.status_code == 200
        geo = resp.json()["geometry"]
        for field in (
            "throat_area_m2", "throat_area_cm2", "mouth_area_m2", "mouth_area_cm2",
            "path_length_m", "path_length_cm", "cutoff_frequency_hz",
            "hyperbolic_t", "profile_type", "expansion_ratio_achieved",
        ):
            assert field in geo, f"Missing geometry field: {field}"

    def test_chambers_contains_all_required_fields(self, client):
        """HornSynthesisChambers response contains all expected fields."""
        resp = client.post("/horn-synthesis/compute", json={
            "mode": "from_specs",
            "f_lower": 50.0,
            "f_upper": 5000.0,
            "target_qts": 0.65,
            "throat_fraction": 1.0,
            "profile_type": "hyperbolic",
        })
        assert resp.status_code == 200
        chambers = resp.json()["chambers"]
        for field in ("vrc_m3", "vrc_L", "lrc_m", "vtc_m3", "atc_m2"):
            assert field in chambers, f"Missing chamber field: {field}"

    def test_warnings_and_explanations_present(self, client):
        """Response includes warnings dict and explanations dict."""
        resp = client.post("/horn-synthesis/compute", json={
            "mode": "from_specs",
            "f_lower": 50.0,
            "f_upper": 5000.0,
            "target_qts": 0.65,
            "throat_fraction": 1.0,
            "profile_type": "hyperbolic",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert "warnings" in data
        assert "explanations" in data

    def test_expansion_ratio_none_uses_default(self, client):
        """When expansion_ratio is None, a default is computed and returned."""
        resp = client.post("/horn-synthesis/compute", json={
            "mode": "from_specs",
            "f_lower": 50.0,
            "f_upper": 5000.0,
            "target_qts": 0.65,
            "throat_fraction": 1.0,
            "expansion_ratio": None,
            "profile_type": "hyperbolic",
        })
        assert resp.status_code == 200
        geo = resp.json()["geometry"]
        assert geo["expansion_ratio_achieved"] is not None
        assert geo["expansion_ratio_achieved"] >= 6.0

    def test_exponential_profile(self, client):
        """'exponential' is accepted as a valid profile_type."""
        resp = client.post("/horn-synthesis/compute", json={
            "mode": "from_specs",
            "f_lower": 60.0,
            "f_upper": 5000.0,
            "target_qts": 0.65,
            "throat_fraction": 0.8,
            "profile_type": "exponential",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["geometry"]["profile_type"] == "exponential"

    def test_catenoidal_profile(self, client):
        """'catenoidal' is accepted as a valid profile_type."""
        resp = client.post("/horn-synthesis/compute", json={
            "mode": "from_specs",
            "f_lower": 60.0,
            "f_upper": 5000.0,
            "target_qts": 0.65,
            "throat_fraction": 0.8,
            "profile_type": "catenoidal",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["geometry"]["profile_type"] == "catenoidal"

    def test_yaml_snippet_contains_key_values(self, client):
        """The returned YAML snippet contains the computed geometry values."""
        resp = client.post("/horn-synthesis/compute", json={
            "mode": "from_specs",
            "f_lower": 50.0,
            "f_upper": 5000.0,
            "target_qts": 0.65,
            "throat_fraction": 1.0,
            "profile_type": "hyperbolic",
        })
        assert resp.status_code == 200
        yaml_snippet = resp.json()["yaml_snippet"]
        assert "BLH" in yaml_snippet
        assert "path_length:" in yaml_snippet
        assert "throat_area:" in yaml_snippet


class TestHornSynthesisErrors:
    """Error-case tests for POST /horn-synthesis/compute."""

    def test_invalid_profile_type_returns_422(self, client):
        """Unknown profile_type must return 422 with a clear message."""
        resp = client.post("/horn-synthesis/compute", json={
            "mode": "from_specs",
            "f_lower": 50.0,
            "f_upper": 5000.0,
            "target_qts": 0.65,
            "throat_fraction": 1.0,
            "profile_type": "BOGUS_TYPE",
        })
        assert resp.status_code == 422
        # Pydantic returns a list of validation errors
        detail = resp.json()["detail"]
        assert isinstance(detail, list)
        assert any(
            "profile_type" in str(e) and "BOGUS_TYPE" in str(e)
            for e in detail
        ), f"Expected profile_type error with 'BOGUS_TYPE' in: {detail}"

    def test_invalid_mode_returns_422(self, client):
        """mode must be 'with_drive' or 'from_specs' — unknown mode returns 422."""
        resp = client.post("/horn-synthesis/compute", json={
            "mode": "BOGUS_MODE",
            "f_lower": 50.0,
            "f_upper": 5000.0,
            "target_qts": 0.65,
            "throat_fraction": 1.0,
            "profile_type": "hyperbolic",
        })
        assert resp.status_code == 422
        assert "BOGUS_MODE" in resp.json()["detail"]

    def test_throat_fraction_exceeds_one_returns_422(self, client):
        """throat_fraction > 1.0 (S1 > Sd) must return 422."""
        resp = client.post("/horn-synthesis/compute", json={
            "mode": "from_specs",
            "f_lower": 50.0,
            "f_upper": 5000.0,
            "target_qts": 0.65,
            "throat_fraction": 1.5,  # > 1.0
            "profile_type": "hyperbolic",
        })
        assert resp.status_code == 422

    def test_throat_fraction_negative_returns_422(self, client):
        """Negative throat_fraction must return 422."""
        resp = client.post("/horn-synthesis/compute", json={
            "mode": "from_specs",
            "f_lower": 50.0,
            "f_upper": 5000.0,
            "target_qts": 0.65,
            "throat_fraction": -0.5,
            "profile_type": "hyperbolic",
        })
        assert resp.status_code == 422

    def test_expansion_ratio_less_than_one_returns_422(self, client):
        """expansion_ratio < 1 (mouth smaller than throat) must return 422."""
        resp = client.post("/horn-synthesis/compute", json={
            "mode": "from_specs",
            "f_lower": 50.0,
            "f_upper": 5000.0,
            "target_qts": 0.65,
            "throat_fraction": 1.0,
            "expansion_ratio": 0.5,  # S2 < S1 — physically impossible
            "profile_type": "hyperbolic",
        })
        assert resp.status_code == 422
        assert "greater than S1" in resp.json()["detail"]

    def test_f_lower_zero_returns_422(self, client):
        """f_lower = 0 must return 422 (schema gt=0)."""
        resp = client.post("/horn-synthesis/compute", json={
            "mode": "from_specs",
            "f_lower": 0.0,
            "f_upper": 5000.0,
            "target_qts": 0.65,
            "throat_fraction": 1.0,
            "profile_type": "hyperbolic",
        })
        assert resp.status_code == 422

    def test_f_lower_negative_returns_422(self, client):
        """Negative f_lower must return 422 (schema gt=0)."""
        resp = client.post("/horn-synthesis/compute", json={
            "mode": "from_specs",
            "f_lower": -10.0,
            "f_upper": 5000.0,
            "target_qts": 0.65,
            "throat_fraction": 1.0,
            "profile_type": "hyperbolic",
        })
        assert resp.status_code == 422

    def test_expansion_ratio_zero_returns_422(self, client):
        """expansion_ratio = 0 must return 422 (schema ge=0, and S2 must be > S1)."""
        resp = client.post("/horn-synthesis/compute", json={
            "mode": "from_specs",
            "f_lower": 50.0,
            "f_upper": 5000.0,
            "target_qts": 0.65,
            "throat_fraction": 1.0,
            "expansion_ratio": 0.0,
            "profile_type": "hyperbolic",
        })
        assert resp.status_code == 422
