"""API tests for Throat Adapter endpoints: POST /throat-adapter/compute, GET /throat-adapter/export, GET /throat-adapter/profile."""

import sys
from pathlib import Path

# Allow imports when running from pyhorn_api/tests/
_PYHORN_ROOT = Path(__file__).resolve().parent.parent.parent  # = /Users/guillaume/pyhorn
sys.path.insert(0, str(_GDB1))

import pytest
from fastapi.testclient import TestClient

from pyhorn_api.app import app


@pytest.fixture
def client():
    return TestClient(app)


def test_throat_adapter_compute_returns_200(client):
    """Smoke test: /throat-adapter/compute returns 200 OK for valid input."""
    payload = {
        "D1_mm": 50.0,
        "D2_mm": 100.0,
        "A1_deg": 30.0,
        "A2_deg": 30.0,
        "profile_type": "conical",
    }
    response = client.post("/throat-adapter/compute", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "ap1_m2" in data
    assert "lpt_m" in data
    assert "minimum_length_m" in data
    assert "profile_type" in data
    assert "profile" in data


def test_throat_adapter_compute_with_explicit_length(client):
    """Test with explicit length override."""
    payload = {
        "D1_mm": 50.0,
        "D2_mm": 100.0,
        "A1_deg": 30.0,
        "A2_deg": 30.0,
        "profile_type": "conical",
        "length_mm": 50.0,
    }
    response = client.post("/throat-adapter/compute", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["lpt_m"] == pytest.approx(0.050, rel=1e-3)


def test_throat_adapter_compute_profile_has_expected_keys(client):
    """Profile dict should contain x, area, diam, A0, Ap1."""
    payload = {
        "D1_mm": 40.0,
        "D2_mm": 80.0,
        "A1_deg": 45.0,
        "A2_deg": 45.0,
        "profile_type": "exponential",
    }
    response = client.post("/throat-adapter/compute", json=payload)
    assert response.status_code == 200
    profile = response.json()["profile"]
    assert "x" in profile
    assert "area" in profile
    assert "diam" in profile
    assert "A0" in profile
    assert "Ap1" in profile
    assert len(profile["x"]) == 101
    assert len(profile["area"]) == 101
    assert len(profile["diam"]) == 101


def test_throat_adapter_compute_cylindrical(client):
    """Cylindrical adapter: lpt should be 0."""
    payload = {
        "D1_mm": 50.0,
        "D2_mm": 50.0,
        "A1_deg": 0.0,
        "A2_deg": 0.0,
        "profile_type": "cylindrical",
    }
    response = client.post("/throat-adapter/compute", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["lpt_m"] == 0.0


class TestThroatAdapterExport:
    """Smoke tests for GET /throat-adapter/export."""

    def test_throat_adapter_export_returns_yaml(self, client):
        """GET /throat-adapter/export should return a YAML snippet."""
        response = client.get(
            "/throat-adapter/export",
            params={
                "D1_mm": 50.0,
                "D2_mm": 100.0,
                "A1_deg": 30.0,
                "A2_deg": 30.0,
                "profile_type": "conical",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "yaml" in data
        yaml_str = data["yaml"]
        assert "throat_adapter:" in yaml_str
        assert "type: conical" in yaml_str
        assert "ap1:" in yaml_str
        assert "lpt:" in yaml_str

    def test_throat_adapter_export_exponential(self, client):
        """Export with exponential profile type."""
        response = client.get(
            "/throat-adapter/export",
            params={
                "D1_mm": 40.0,
                "D2_mm": 80.0,
                "A1_deg": 45.0,
                "A2_deg": 45.0,
                "profile_type": "exponential",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "type: exponential" in data["yaml"]

    def test_throat_adapter_export_with_explicit_length(self, client):
        """Export with explicit length override."""
        response = client.get(
            "/throat-adapter/export",
            params={
                "D1_mm": 50.0,
                "D2_mm": 100.0,
                "A1_deg": 30.0,
                "A2_deg": 30.0,
                "profile_type": "conical",
                "length_mm": 60.0,
            },
        )
        assert response.status_code == 200
        data = response.json()
        # lpt should be ~0.060 m (60 mm)
        assert "lpt: 0.0600" in data["yaml"]

    def test_throat_adapter_export_parabolic(self, client):
        """Export with parabolic profile type."""
        response = client.get(
            "/throat-adapter/export",
            params={
                "D1_mm": 50.0,
                "D2_mm": 90.0,
                "A1_deg": 30.0,
                "A2_deg": 30.0,
                "profile_type": "parabolic",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "type: parabolic" in data["yaml"]


# ── Error-case tests ────────────────────────────────────────────────────────────

class TestThroatAdapterComputeErrors:
    """Error-case tests for POST /throat-adapter/compute."""

    def test_negative_D1_returns_422(self, client):
        """Negative input diameter must return 422 with a clear message."""
        resp = client.post(
            "/throat-adapter/compute",
            json={
                "D1_mm": -50.0,
                "D2_mm": 100.0,
                "A1_deg": 30.0,
                "A2_deg": 30.0,
                "profile_type": "conical",
            },
        )
        assert resp.status_code == 422
        assert "D1 must be a positive diameter" in resp.json()["detail"]

    def test_negative_D2_returns_422(self, client):
        """Negative output diameter must return 422."""
        resp = client.post(
            "/throat-adapter/compute",
            json={
                "D1_mm": 50.0,
                "D2_mm": -100.0,
                "A1_deg": 30.0,
                "A2_deg": 30.0,
                "profile_type": "conical",
            },
        )
        assert resp.status_code == 422
        assert "D2 must be a positive diameter" in resp.json()["detail"]

    def test_zero_D1_returns_422(self, client):
        """Zero input diameter must return 422."""
        resp = client.post(
            "/throat-adapter/compute",
            json={
                "D1_mm": 0.0,
                "D2_mm": 100.0,
                "A1_deg": 30.0,
                "A2_deg": 30.0,
                "profile_type": "conical",
            },
        )
        assert resp.status_code == 422
        assert "positive diameter" in resp.json()["detail"]

    def test_zero_D2_returns_422(self, client):
        """Zero output diameter must return 422."""
        resp = client.post(
            "/throat-adapter/compute",
            json={
                "D1_mm": 50.0,
                "D2_mm": 0.0,
                "A1_deg": 30.0,
                "A2_deg": 30.0,
                "profile_type": "conical",
            },
        )
        assert resp.status_code == 422
        assert "positive diameter" in resp.json()["detail"]

    def test_invalid_profile_type_returns_422(self, client):
        """Unknown profile type must return 422."""
        resp = client.post(
            "/throat-adapter/compute",
            json={
                "D1_mm": 50.0,
                "D2_mm": 100.0,
                "A1_deg": 30.0,
                "A2_deg": 30.0,
                "profile_type": "sinusoidal",
            },
        )
        assert resp.status_code == 422
        assert "profile_type must be one of" in resp.json()["detail"]

    def test_negative_explicit_length_returns_422(self, client):
        """Negative explicit length override must return 422."""
        resp = client.post(
            "/throat-adapter/compute",
            json={
                "D1_mm": 50.0,
                "D2_mm": 100.0,
                "A1_deg": 30.0,
                "A2_deg": 30.0,
                "profile_type": "conical",
                "length_mm": -20.0,
            },
        )
        assert resp.status_code == 422


class TestThroatAdapterExportErrors:
    """Error-case tests for GET /throat-adapter/export."""

    def test_negative_D1_returns_422(self, client):
        resp = client.get(
            "/throat-adapter/export",
            params={
                "D1_mm": -50.0,
                "D2_mm": 100.0,
                "A1_deg": 30.0,
                "A2_deg": 30.0,
                "profile_type": "conical",
            },
        )
        assert resp.status_code == 422
        assert "positive diameter" in resp.json()["detail"]

    def test_invalid_profile_type_returns_422(self, client):
        resp = client.get(
            "/throat-adapter/export",
            params={
                "D1_mm": 50.0,
                "D2_mm": 100.0,
                "A1_deg": 30.0,
                "A2_deg": 30.0,
                "profile_type": "pyramidal",
            },
        )
        assert resp.status_code == 422
        assert "profile_type must be one of" in resp.json()["detail"]

    def test_missing_required_params_returns_422(self, client):
        """Omitting required parameters must return 422."""
        resp = client.get("/throat-adapter/export", params={"D1_mm": 50.0})
        assert resp.status_code == 422


class TestThroatAdapterProfile:
    """Smoke tests for GET /throat-adapter/profile."""

    def test_throat_adapter_profile_returns_200(self, client):
        """Smoke test: /throat-adapter/profile returns 200 for valid input."""
        response = client.get(
            "/throat-adapter/profile",
            params={
                "d1": 50.0,
                "d2": 100.0,
                "a1": 30.0,
                "a2": 30.0,
                "type": "conical",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "x" in data
        assert "area" in data
        assert "diam" in data
        assert "A0" in data
        assert "Ap1" in data

    def test_throat_adapter_profile_conical_default_n_points(self, client):
        """Default n_points should produce 101-point profile arrays."""
        response = client.get(
            "/throat-adapter/profile",
            params={
                "d1": 40.0,
                "d2": 80.0,
                "a1": 45.0,
                "a2": 45.0,
                "type": "conical",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data["x"]) == 101
        assert len(data["area"]) == 101
        assert len(data["diam"]) == 101

    def test_throat_adapter_profile_exponential(self, client):
        """Profile with exponential profile type."""
        response = client.get(
            "/throat-adapter/profile",
            params={
                "d1": 40.0,
                "d2": 80.0,
                "a1": 45.0,
                "a2": 45.0,
                "type": "exponential",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data["x"]) == 101
        assert data["A0"] > 0
        assert data["Ap1"] > 0
        # A0 and Ap1 represent absolute areas regardless of expansion direction

    def test_throat_adapter_profile_custom_n_points(self, client):
        """Custom n_points should change the array length."""
        response = client.get(
            "/throat-adapter/profile",
            params={
                "d1": 50.0,
                "d2": 100.0,
                "a1": 30.0,
                "a2": 30.0,
                "type": "parabolic",
                "n_points": 51,
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data["x"]) == 51
        assert len(data["area"]) == 51
        assert len(data["diam"]) == 51

    def test_throat_adapter_profile_cylindrical(self, client):
        """Cylindrical adapter: A0 should equal Ap1 (no area change)."""
        response = client.get(
            "/throat-adapter/profile",
            params={
                "d1": 50.0,
                "d2": 50.0,
                "a1": 0.0,
                "a2": 0.0,
                "type": "cylindrical",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["A0"] == data["Ap1"]


class TestThroatAdapterProfileErrors:
    """Error-case tests for GET /throat-adapter/profile."""

    def test_negative_d1_returns_422(self, client):
        """Negative input diameter must return 422."""
        resp = client.get(
            "/throat-adapter/profile",
            params={
                "d1": -50.0,
                "d2": 100.0,
                "a1": 30.0,
                "a2": 30.0,
                "type": "conical",
            },
        )
        assert resp.status_code == 422
        assert "positive diameter" in resp.json()["detail"]

    def test_negative_d2_returns_422(self, client):
        """Negative output diameter must return 422."""
        resp = client.get(
            "/throat-adapter/profile",
            params={
                "d1": 50.0,
                "d2": -100.0,
                "a1": 30.0,
                "a2": 30.0,
                "type": "conical",
            },
        )
        assert resp.status_code == 422
        assert "positive diameter" in resp.json()["detail"]

    def test_zero_d1_returns_422(self, client):
        """Zero input diameter must return 422."""
        resp = client.get(
            "/throat-adapter/profile",
            params={
                "d1": 0.0,
                "d2": 100.0,
                "a1": 30.0,
                "a2": 30.0,
                "type": "conical",
            },
        )
        assert resp.status_code == 422
        assert "positive diameter" in resp.json()["detail"]

    def test_zero_d2_returns_422(self, client):
        """Zero output diameter must return 422."""
        resp = client.get(
            "/throat-adapter/profile",
            params={
                "d1": 50.0,
                "d2": 0.0,
                "a1": 30.0,
                "a2": 30.0,
                "type": "conical",
            },
        )
        assert resp.status_code == 422
        assert "positive diameter" in resp.json()["detail"]

    def test_invalid_profile_type_returns_422(self, client):
        """Unknown profile type must return 422."""
        resp = client.get(
            "/throat-adapter/profile",
            params={
                "d1": 50.0,
                "d2": 100.0,
                "a1": 30.0,
                "a2": 30.0,
                "type": "sinusoidal",
            },
        )
        assert resp.status_code == 422
        assert "profile_type must be one of" in resp.json()["detail"]

    def test_missing_required_params_returns_422(self, client):
        """Omitting required query parameters must return 422."""
        resp = client.get("/throat-adapter/profile", params={"d1": 50.0})
        assert resp.status_code == 422
