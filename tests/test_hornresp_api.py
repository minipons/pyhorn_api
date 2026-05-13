"""API tests for POST /hornresp endpoint."""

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


class TestHornrespEndpoint:
    """Tests for POST /hornresp."""

    def test_valid_exp_profile_returns_200(self, client):
        """exp profile with s1, s2, l12 — F12 is computed internally (must be consistent)."""
        resp = client.post("/hornresp", json={
            "s1": 10.0,
            "s2": 100.0,
            "l12": 100.0,
            "profile_type": "exp",
            "enclosure_type": "BLH",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["s1_cm2"] == 10.0
        assert data["s2_cm2"] == 100.0
        assert data["profile_type"] == "exponential"
        assert data["enclosure_type"] == "BLH"
        # F12 should be computed, not the default None
        assert data["f12_hz"] is not None
        assert data["f12_hz"] > 0

    def test_valid_hyp_profile_returns_200(self, client):
        """hyp profile with s1, s2, f12, t — l12 is computed and hyp_cm may be absent."""
        resp = client.post("/hornresp", json={
            "s1": 5.0,
            "s2": 80.0,
            "f12": 80.0,
            "t": 0.7,
            "profile_type": "hyp",
            "enclosure_type": "FLH",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["profile_type"] == "hyperbolic"
        assert data["t"] == 0.7
        assert data["l12_cm"] is not None
        assert data["l12_cm"] > 0

    def test_hyp_profile_solves_with_hyp_cm(self, client):
        """hyp profile can accept hyp_cm (axis length) instead of l12."""
        resp = client.post("/hornresp", json={
            "s1": 5.0,
            "s2": 80.0,
            "f12": 80.0,
            "hyp": 60.0,
            "profile_type": "hyp",
            "enclosure_type": "BLH",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert "path_length_m" in data
        assert data["path_length_m"] > 0

    def test_con_profile_returns_200(self, client):
        """con profile with s1, s2, l12 returns valid conical geometry."""
        resp = client.post("/hornresp", json={
            "s1": 10.0,
            "s2": 60.0,
            "l12": 40.0,
            "profile_type": "con",
            "enclosure_type": "BLH",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["profile_type"] == "conical"

    def test_par_profile_returns_200(self, client):
        """par profile with s1, s2, l12 returns valid parabolic geometry."""
        resp = client.post("/hornresp", json={
            "s1": 10.0,
            "s2": 60.0,
            "l12": 40.0,
            "profile_type": "par",
            "enclosure_type": "BLH",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["profile_type"] == "parabolic"

    def test_cat_profile_returns_200(self, client):
        """cat (catenoidal) profile returns valid geometry."""
        resp = client.post("/hornresp", json={
            "s1": 10.0,
            "s2": 60.0,
            "l12": 40.0,
            "profile_type": "cat",
            "enclosure_type": "BLH",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["profile_type"] == "catenoidal"

    def test_invalid_profile_type_returns_422(self, client):
        """Unrecognised profile type raises 422."""
        resp = client.post("/hornresp", json={
            "s1": 10.0,
            "s2": 100.0,
            "l12": 100.0,
            "profile_type": "invalid_profile",
            "enclosure_type": "BLH",
        })
        assert resp.status_code == 422

    def test_invalid_profile_params_returns_422(self, client):
        """Invalid profile type string raises 422."""
        resp = client.post("/hornresp", json={
            "s1": 10.0,
            "s2": 100.0,
            "l12": 100.0,
            "profile_type": "totally_invalid",
            "enclosure_type": "BLH",
        })
        assert resp.status_code == 422

    def test_response_includes_all_expected_fields(self, client):
        """All fields in HornrespResponse are present in the response."""
        resp = client.post("/hornresp", json={
            "s1": 10.0,
            "s2": 100.0,
            "l12": 100.0,
            "profile_type": "exp",
            "enclosure_type": "BLH",
        })
        assert resp.status_code == 200
        data = resp.json()
        for field in (
            "s1_cm2", "s2_cm2", "l12_cm", "f12_hz", "t",
            "path_length_m", "throat_area_m2", "mouth_area_m2",
            "u", "flare_constant_m", "profile_type", "enclosure_type",
        ):
            assert field in data, f"Missing field: {field}"


class TestHornrespSchemaValidationErrors:
    """Schema-level validation: gt=0 on numeric fields, Literal on enums.

    These are caught by Pydantic before the route handler runs, returning 422.
    """

    def test_negative_s1_returns_422(self, client):
        """s1 must be > 0 (schema gt=0)."""
        resp = client.post("/hornresp", json={
            "s1": -10.0,
            "s2": 100.0,
            "l12": 100.0,
            "profile_type": "exp",
        })
        assert resp.status_code == 422

    def test_zero_s1_returns_422(self, client):
        """s1 must be > 0, not zero."""
        resp = client.post("/hornresp", json={
            "s1": 0.0,
            "s2": 100.0,
            "l12": 100.0,
            "profile_type": "exp",
        })
        assert resp.status_code == 422

    def test_negative_s2_returns_422(self, client):
        """s2 must be > 0."""
        resp = client.post("/hornresp", json={
            "s1": 10.0,
            "s2": -100.0,
            "l12": 100.0,
            "profile_type": "exp",
        })
        assert resp.status_code == 422

    def test_zero_l12_returns_422(self, client):
        """l12 must be > 0."""
        resp = client.post("/hornresp", json={
            "s1": 10.0,
            "s2": 100.0,
            "l12": 0.0,
            "profile_type": "exp",
        })
        assert resp.status_code == 422

    def test_negative_l12_returns_422(self, client):
        """l12 must be > 0."""
        resp = client.post("/hornresp", json={
            "s1": 10.0,
            "s2": 100.0,
            "l12": -50.0,
            "profile_type": "exp",
        })
        assert resp.status_code == 422

    def test_negative_f12_returns_422(self, client):
        """f12 must be > 0 for exp profiles."""
        resp = client.post("/hornresp", json={
            "s1": 10.0,
            "s2": 100.0,
            "f12": -80.0,
            "l12": 100.0,
            "profile_type": "exp",
        })
        assert resp.status_code == 422

    def test_zero_f12_returns_422(self, client):
        """f12 must be > 0."""
        resp = client.post("/hornresp", json={
            "s1": 10.0,
            "s2": 100.0,
            "f12": 0.0,
            "l12": 100.0,
            "profile_type": "exp",
        })
        assert resp.status_code == 422

    def test_negative_hyp_returns_422(self, client):
        """hyp (axis length) must be > 0."""
        resp = client.post("/hornresp", json={
            "s1": 5.0,
            "s2": 80.0,
            "f12": 80.0,
            "hyp": -60.0,
            "profile_type": "hyp",
        })
        assert resp.status_code == 422

    def test_invalid_enclosure_type_returns_422(self, client):
        """enclosure_type must be BLH or FLH (Literal constraint)."""
        resp = client.post("/hornresp", json={
            "s1": 10.0,
            "s2": 100.0,
            "l12": 100.0,
            "profile_type": "exp",
            "enclosure_type": "TH",
        })
        assert resp.status_code == 422

    def test_empty_enclosure_type_returns_422(self, client):
        """Empty enclosure_type is not a valid Literal value."""
        resp = client.post("/hornresp", json={
            "s1": 10.0,
            "s2": 100.0,
            "l12": 100.0,
            "profile_type": "exp",
            "enclosure_type": "",
        })
        assert resp.status_code == 422

    def test_full_profile_type_names_accepted(self, client):
        """Full profile type names (hyperbolic, exponential, etc.) are valid Literals.

        Note: hyperbolic requires 4 of S1,S2,F12,T,Hyp — needs f12 or hyp extra param.
        """
        # exp/con/par/cat: s1, s2, l12 are sufficient
        for short_name, payload in {
            "exponential": {"s1": 10.0, "s2": 60.0, "l12": 40.0},
            "conical":     {"s1": 10.0, "s2": 60.0, "l12": 40.0},
            "parabolic":   {"s1": 10.0, "s2": 60.0, "l12": 40.0},
            "catenoidal":  {"s1": 10.0, "s2": 60.0, "l12": 40.0},
        }.items():
            resp = client.post("/hornresp", json={
                **payload,
                "profile_type": short_name,
                "enclosure_type": "BLH",
            })
            assert resp.status_code == 200, f"profile_type={short_name} should be valid"

        # hyperbolic: needs f12 too
        resp = client.post("/hornresp", json={
            "s1": 5.0, "s2": 80.0, "f12": 80.0, "t": 0.7,
            "profile_type": "hyperbolic",
            "enclosure_type": "BLH",
        })
        assert resp.status_code == 200, "profile_type=hyperbolic should be valid"


class TestHornrespSolverErrors:
    """Route-level errors: caught by try/except in the route handler, returned as 422."""

    def test_hyp_profile_missing_required_params_returns_422(self, client):
        """hyp profile requires f12 (or hyp) — without it the solver raises ValueError."""
        resp = client.post("/hornresp", json={
            "s1": 5.0,
            "s2": 80.0,
            "profile_type": "hyp",
            "enclosure_type": "BLH",
            # f12, t, and hyp all absent
        })
        # Should fail at solver level with a 422 from ValueError
        assert resp.status_code == 422
