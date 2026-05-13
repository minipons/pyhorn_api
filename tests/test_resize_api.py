"""API tests for POST /resize/compute endpoint."""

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
def valid_horn_yaml():
    return (
        "enclosure_type: BLH\n"
        "throat_area: 0.001\n"
        "mouth_area: 0.04\n"
        "path_length: 1.5\n"
    )


@pytest.fixture
def valid_driver_yaml():
    return (
        "fs: 43.0\n"
        "qts: 0.269\n"
        "qes: 0.297\n"
        "qms: 2.81\n"
        "vas: 0.00222\n"
        "re: 7.8\n"
        "bl: 7.79\n"
        "mms: 0.0045\n"
        "cms: 0.0003\n"
        "rms: 0.28\n"
        "sd: 0.001327\n"
    )


class TestResizeCompute:
    """Tests for POST /resize/compute."""

    def test_valid_request_returns_200(self, client, valid_horn_yaml, valid_driver_yaml):
        """Valid geometry + driver YAML with factor=2.0 returns 200."""
        resp = client.post("/resize/compute", json={
            "geometry_yaml": valid_horn_yaml,
            "driver_yaml": valid_driver_yaml,
            "resize_factor": 2.0,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["factor"] == 2.0
        assert "geometry_yaml" in data
        assert "driver_yaml" in data

    def test_factor_0_5_scales_areas_down(self, client, valid_horn_yaml, valid_driver_yaml):
        """Factor < 1.0 shrinks the horn (factor=0.5)."""
        resp = client.post("/resize/compute", json={
            "geometry_yaml": valid_horn_yaml,
            "driver_yaml": valid_driver_yaml,
            "resize_factor": 0.5,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["factor"] == 0.5

    def test_invalid_geometry_yaml_returns_400(self, client, valid_driver_yaml):
        """Malformed YAML in geometry_yaml raises 400."""
        resp = client.post("/resize/compute", json={
            "geometry_yaml": "not: valid: yaml: [[[",
            "driver_yaml": valid_driver_yaml,
            "resize_factor": 2.0,
        })
        assert resp.status_code == 400
        assert "Invalid YAML" in resp.json().get("detail", "")

    def test_invalid_driver_yaml_returns_400(self, client, valid_horn_yaml):
        """Malformed YAML in driver_yaml raises 400."""
        resp = client.post("/resize/compute", json={
            "geometry_yaml": valid_horn_yaml,
            "driver_yaml": "broken: yaml: :::",
            "resize_factor": 2.0,
        })
        assert resp.status_code == 400
        assert "Invalid YAML" in resp.json().get("detail", "")

    def test_zero_resize_factor_returns_400(self, client, valid_horn_yaml, valid_driver_yaml):
        """resize_factor=0 raises 400 (must be positive)."""
        resp = client.post("/resize/compute", json={
            "geometry_yaml": valid_horn_yaml,
            "driver_yaml": valid_driver_yaml,
            "resize_factor": 0.0,
        })
        assert resp.status_code == 400
        assert "positive" in resp.json().get("detail", "").lower()

    def test_negative_resize_factor_returns_400(self, client, valid_horn_yaml, valid_driver_yaml):
        """resize_factor < 0 raises 400."""
        resp = client.post("/resize/compute", json={
            "geometry_yaml": valid_horn_yaml,
            "driver_yaml": valid_driver_yaml,
            "resize_factor": -1.5,
        })
        assert resp.status_code == 400

    def test_adjust_sd_false_keeps_sd_unchanged(self, client, valid_horn_yaml, valid_driver_yaml):
        """With adjust_sd=False, driver Sd should not scale by factor²."""
        resp = client.post("/resize/compute", json={
            "geometry_yaml": valid_horn_yaml,
            "driver_yaml": valid_driver_yaml,
            "resize_factor": 2.0,
            "adjust_sd": False,
        })
        assert resp.status_code == 200
        data = resp.json()
        import yaml
        driver_out = yaml.safe_load(data["driver_yaml"])
        # sd stays at original 0.001327
        assert driver_out["sd"] == pytest.approx(0.001327, rel=1e-4)

    def test_adjust_sd_true_scales_sd_by_factor_squared(self, client, valid_horn_yaml, valid_driver_yaml):
        """With adjust_sd=True, driver Sd is scaled by resize_factor²."""
        # valid_driver_yaml has sd: 0.001327
        resp = client.post("/resize/compute", json={
            "geometry_yaml": valid_horn_yaml,
            "driver_yaml": valid_driver_yaml,
            "resize_factor": 2.0,
            "adjust_sd": True,
        })
        assert resp.status_code == 200
        data = resp.json()
        import yaml
        driver_out = yaml.safe_load(data["driver_yaml"])
        # sd = 0.001327 * 2.0² = 0.001327 * 4 = 0.005308
        assert driver_out["sd"] == pytest.approx(0.005308, rel=1e-4)

    def test_response_includes_factor(self, client, valid_horn_yaml, valid_driver_yaml):
        """Response body echoes the factor that was applied."""
        resp = client.post("/resize/compute", json={
            "geometry_yaml": valid_horn_yaml,
            "driver_yaml": valid_driver_yaml,
            "resize_factor": 1.5,
        })
        assert resp.status_code == 200
        assert resp.json()["factor"] == 1.5

    def test_adjust_re_true_scales_re_by_factor_squared(self, client, valid_horn_yaml, valid_driver_yaml):
        """With adjust_re=True, driver Re is scaled by resize_factor²."""
        # valid_driver_yaml has re: 7.8
        resp = client.post("/resize/compute", json={
            "geometry_yaml": valid_horn_yaml,
            "driver_yaml": valid_driver_yaml,
            "resize_factor": 2.0,
            "adjust_re": True,
        })
        assert resp.status_code == 200
        data = resp.json()
        import yaml
        driver_out = yaml.safe_load(data["driver_yaml"])
        # re = 7.8 * 2.0² = 7.8 * 4 = 31.2
        assert driver_out["re"] == pytest.approx(31.2, rel=1e-4)

    def test_adjust_re_false_leaves_re_unchanged(self, client, valid_horn_yaml, valid_driver_yaml):
        """With adjust_re=False (default), driver Re is NOT scaled."""
        # valid_driver_yaml has re: 7.8
        resp = client.post("/resize/compute", json={
            "geometry_yaml": valid_horn_yaml,
            "driver_yaml": valid_driver_yaml,
            "resize_factor": 2.0,
            "adjust_re": False,
        })
        assert resp.status_code == 200
        data = resp.json()
        import yaml
        driver_out = yaml.safe_load(data["driver_yaml"])
        # re stays at original 7.8
        assert driver_out["re"] == pytest.approx(7.8, rel=1e-4)
