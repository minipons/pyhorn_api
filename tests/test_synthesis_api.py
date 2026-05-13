"""API tests for Synthesis endpoints: POST /synthesize, GET /synthesize/{task_id}, GET /results."""

import pytest
import sys
from pathlib import Path

_GDB1 = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_GDB1))
sys.path.insert(0, str(_GDB1 / "pyhorn_ui"))

from fastapi.testclient import TestClient
from pyhorn_ui.server import app


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture
def client():
    return TestClient(app)


# Valid driver params matching a Fostex FE166NV2-like driver
VALID_SYNTH_REQUEST = {
    "fs": 43.0,
    "qts": 0.265,
    "qes": 0.272,
    "qms": 4.2,
    "vas": 36.0,
    "re": 6.2,
    "bl": 9.1,
    "mms": 5.5,
    "cms": 0.25,
    "rms": 0.45,
    "sd": 0.013,
    "voltage": 2.83,
    "le": 0.0,
    "xmax": 0.0,
    "fmin": 80.0,
    "fmax": 5000.0,
    "mouth_area_max": 0.25,
    "path_length_max": 1.5,
    "profile_types": ["straight", "exponential"],
}


# ── POST /synthesize ──────────────────────────────────────────────────────────

class TestSynthesizeSmoke:
    """Smoke tests for POST /synthesize."""

    def test_returns_200(self, client):
        resp = client.post("/synthesize", json=VALID_SYNTH_REQUEST)
        assert resp.status_code == 200

    def test_returns_task_id_and_status(self, client):
        data = client.post("/synthesize", json=VALID_SYNTH_REQUEST).json()
        assert "task_id" in data
        assert "status" in data
        assert data["status"] == "running"

    def test_task_id_is_a_string(self, client):
        data = client.post("/synthesize", json=VALID_SYNTH_REQUEST).json()
        assert isinstance(data["task_id"], str)

    def test_valid_request_with_minimal_fields(self, client):
        """Only the required driver params — no optional fields."""
        minimal = {
            "fs": 43.0,
            "qts": 0.265,
            "qes": 0.272,
            "qms": 4.2,
            "vas": 36.0,
            "re": 6.2,
            "bl": 9.1,
            "mms": 5.5,
            "cms": 0.25,
            "rms": 0.45,
            "sd": 0.013,
        }
        resp = client.post("/synthesize", json=minimal)
        assert resp.status_code == 200
        data = resp.json()
        assert "task_id" in data

    def test_valid_request_with_profile_types(self, client):
        """profile_types filter is accepted."""
        payload = {**VALID_SYNTH_REQUEST, "profile_types": ["straight"]}
        resp = client.post("/synthesize", json=payload)
        assert resp.status_code == 200


class TestSynthesizeValidation:
    """Error-case tests for POST /synthesize — validation and bad input."""

    def test_missing_fs_returns_422(self, client):
        payload = {k: v for k, v in VALID_SYNTH_REQUEST.items() if k != "fs"}
        resp = client.post("/synthesize", json=payload)
        assert resp.status_code == 422

    def test_missing_qts_returns_422(self, client):
        payload = {k: v for k, v in VALID_SYNTH_REQUEST.items() if k != "qts"}
        resp = client.post("/synthesize", json=payload)
        assert resp.status_code == 422

    def test_missing_sd_returns_422(self, client):
        payload = {k: v for k, v in VALID_SYNTH_REQUEST.items() if k != "sd"}
        resp = client.post("/synthesize", json=payload)
        assert resp.status_code == 422

    def test_empty_body_returns_422(self, client):
        resp = client.post("/synthesize", json={})
        assert resp.status_code == 422


# ── GET /synthesize/{task_id} ─────────────────────────────────────────────────

class TestSynthesizeResult:
    """Tests for GET /synthesize/{task_id}."""

    def test_unknown_task_id_returns_404(self, client):
        resp = client.get("/synthesize/nonexistent_task_id_99999")
        assert resp.status_code == 404

    def test_valid_task_id_returns_200(self, client):
        # First kick off a synthesis task
        create_resp = client.post("/synthesize", json=VALID_SYNTH_REQUEST)
        assert create_resp.status_code == 200
        task_id = create_resp.json()["task_id"]

        # Poll the task endpoint
        resp = client.get(f"/synthesize/{task_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert "status" in data

    def test_task_status_is_running_immediately_after_create(self, client):
        """Status should be 'running' right after the POST returns."""
        create_resp = client.post("/synthesize", json=VALID_SYNTH_REQUEST)
        task_id = create_resp.json()["task_id"]
        data = client.get(f"/synthesize/{task_id}").json()
        assert data["status"] == "running"


# ── GET /results ───────────────────────────────────────────────────────────────

class TestResultsEndpoint:
    """Tests for GET /results — returns the last computed simulation result."""

    def test_no_results_yet_returns_404(self, client):
        """Without a prior /simulate call, /results should return 404."""
        resp = client.get("/results")
        # After server restart (TestClient creates a fresh app), no sim has run yet
        assert resp.status_code == 404
        assert "No simulation results yet" in resp.json()["detail"]

    def test_results_after_simulate_returns_200_with_valid_shape(self, client):
        """After a successful /simulate call, /results must return 200 with the expected fields."""
        import yaml

        # Minimal valid driver YAML (Fostex FE166NV2-like)
        driver_yaml = yaml.safe_load("""
fs: 49.6
re: 7.8
bl: 7.75
sd: 0.0132
cms: 0.00149
mms: 0.00604
rms: 0.27
vas: 0.0369
qts: 0.27
qes: 0.28
qms: 7.88
le: 0.0008
xmax: 0.0015
voltage: 2.83
sensitivity_db:
  - [50, -11.3]
  - [1000, -7.5]
  - [10000, -6.5]
""")

        # Minimal valid horn YAML (straight BLH)
        horn_yaml = yaml.safe_load("""
profile_type: straight
throat_area: 0.008
mouth_area: 0.06
path_length: 1.53
n_segments: 50
ang: 1.5708
lpt: 0.0
enclosure_type: BLH
enclosure_dims: [0.3, 0.6]
width: 0.3
""")

        # First: kick off a simulation
        sim_resp = client.post("/simulate", json={
            "driver_config": yaml.dump(driver_yaml),
            "horn_config": yaml.dump(horn_yaml),
            "fmin": 80.0,
            "fmax": 5000.0,
            "n_points": 200,
        })
        assert sim_resp.status_code == 200, f"Simulate failed: {sim_resp.text}"

        # Second: fetch results
        results_resp = client.get("/results")
        assert results_resp.status_code == 200, f"Results failed: {results_resp.text}"
        data = results_resp.json()

        # Verify expected top-level fields are present
        assert "frequencies" in data
        assert "spl" in data
        assert "impedance" in data
        assert "excursion" in data

        # Verify arrays are non-empty
        assert len(data["frequencies"]) > 0
        assert len(data["spl"]) > 0
        assert len(data["impedance"]) > 0

        # Verify all arrays are lists (not None)
        assert isinstance(data["frequencies"], list)
        assert isinstance(data["spl"], list)
        assert isinstance(data["impedance"], list)

    def test_results_content_type_is_json(self, client):
        """GET /results must report Content-Type: application/json."""
        import yaml

        driver_yaml = yaml.safe_load("""
fs: 49.6
re: 7.8
bl: 7.75
sd: 0.0132
cms: 0.00149
mms: 0.00604
rms: 0.27
vas: 0.0369
qts: 0.27
qes: 0.28
qms: 7.88
le: 0.0008
xmax: 0.0015
voltage: 2.83
sensitivity_db:
  - [50, -11.3]
  - [1000, -7.5]
""")
        horn_yaml = yaml.safe_load("""
profile_type: straight
throat_area: 0.008
mouth_area: 0.06
path_length: 1.53
n_segments: 50
ang: 1.5708
lpt: 0.0
enclosure_type: BLH
enclosure_dims: [0.3, 0.6]
width: 0.3
""")

        client.post("/simulate", json={
            "driver_config": yaml.dump(driver_yaml),
            "horn_config": yaml.dump(horn_yaml),
            "fmin": 80.0,
            "fmax": 5000.0,
            "n_points": 100,
        })
        resp = client.get("/results")
        assert resp.status_code == 200
        assert resp.headers.get("content-type", "").startswith("application/json")

    def test_results_returns_all_frequency_points(self, client):
        """The spl array must have exactly as many entries as the frequencies array."""
        import yaml

        driver_yaml = yaml.safe_load("""
fs: 49.6
re: 7.8
bl: 7.75
sd: 0.0132
cms: 0.00149
mms: 0.00604
rms: 0.27
vas: 0.0369
qts: 0.27
qes: 0.28
qms: 7.88
le: 0.0008
xmax: 0.0015
voltage: 2.83
sensitivity_db:
  - [50, -11.3]
  - [1000, -7.5]
""")
        horn_yaml = yaml.safe_load("""
profile_type: straight
throat_area: 0.008
mouth_area: 0.06
path_length: 1.53
n_segments: 50
ang: 1.5708
lpt: 0.0
enclosure_type: BLH
enclosure_dims: [0.3, 0.6]
width: 0.3
""")

        n_points = 250
        client.post("/simulate", json={
            "driver_config": yaml.dump(driver_yaml),
            "horn_config": yaml.dump(horn_yaml),
            "fmin": 100.0,
            "fmax": 4000.0,
            "n_points": n_points,
        })
        data = client.get("/results").json()
        assert len(data["frequencies"]) == n_points, (
            f"Expected {n_points} frequency points, got {len(data['frequencies'])}"
        )
        assert len(data["spl"]) == n_points, (
            f"Expected {n_points} SPL points, got {len(data['spl'])}"
        )
        # impedance and excursion should also match
        assert len(data["impedance"]) == n_points
        assert len(data["excursion"]) == n_points
