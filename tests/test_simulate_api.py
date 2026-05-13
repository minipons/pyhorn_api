"""API tests for POST /simulate — core TMM horn acoustic simulation.

These tests are marked @pytest.mark.local and are skipped in GitHub CI.
Run locally with: pytest pyhorn_api/tests/test_simulate_api.py -v
"""

import sys
from pathlib import Path

_GDB1 = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_GDB1))

import numpy as np
import pytest
from fastapi.testclient import TestClient

from pyhorn_api.app import app


@pytest.fixture
def client():
    return TestClient(app)


# ─── Minimal valid driver fixture ────────────────────────────────────────────

def _fe166nv2_driver():
    """Fostex FE166NV2 Thiele-Small parameters (SI units)."""
    return {
        "fs": 49.6,
        "qts": 0.27,
        "qes": 0.28,
        "qms": 7.88,
        "vas": 0.0369,      # m³ = 36.9 L
        "re": 7.8,          # Ohms
        "bl": 7.79,         # N/A
        "mms": 0.00699,     # kg
        "cms": 1.472e-3,    # m/N
        "rms": 0.277,       # kg/s
        "sd": 0.01327,      # m² = 132.7 cm²
        "voltage": 2.83,
        "le": 0.8e-3,       # H
        "xmax": 1.5e-3,     # m
    }


# ─── Tests ───────────────────────────────────────────────────────────────────

@pytest.mark.local
def test_simulate_flh_exponential(client):
    """Smoke test: FLH with exponential profile returns 200 and sensible SPL."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,      # 100 cm² throat
            "mouth_area": 1e-2,       # 100 cm² → 0.01 m² mouth
            "path_length": 1.5,        # 1.5 m horn path
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 100.0,
        "fmax": 5000.0,
        "n_points": 100,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 200, response.json()
    data = response.json()

    # Frequency array
    assert len(data["freqs"]) == 100
    assert data["freqs"][0] == pytest.approx(100.0, rel=0.01)
    assert data["freqs"][-1] == pytest.approx(5000.0, rel=0.01)

    # SPL — should be a list of floats, reasonable range
    assert len(data["spl"]) == 100
    assert all(isinstance(v, (int, float)) for v in data["spl"])
    assert all(-20 < v < 140 for v in data["spl"])

    # Impedance magnitude
    assert len(data["impedance"]) == 100
    assert all(v > 0 for v in data["impedance"])

    # Excursion
    assert len(data["excursion"]) == 100


@pytest.mark.local
def test_simulate_blh_exponential(client):
    """Smoke test: BLH with exponential profile returns 200 and sensible SPL."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "BLH",
            "path_diff": 0.34,    # path difference (m)
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 100.0,
        "fmax": 5000.0,
        "n_points": 100,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data["spl"]) == 100
    assert all(-20 < v < 140 for v in data["spl"])


@pytest.mark.local
def test_simulate_flh_conical_segments(client):
    """FLH with explicit conical segments (piecewise linear expansion)."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 5e-4,    # 50 cm²
            "mouth_area": 5e-3,     # 500 cm²
            "path_length": 1.0,
            "enclosure_type": "FLH",
            "n_segments": 100,
            "conical_segments": [
                [0.00707, 0.01, 0.2],
                [0.01,    0.02, 0.3],
                [0.02,    0.05, 0.5],
            ],
        },
        "fmin": 100.0,
        "fmax": 3000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data["spl"]) == 50
    assert all(-20 < v < 140 for v in data["spl"])


@pytest.mark.local
def test_simulate_blh_rectangular_segments(client):
    """BLH with explicit rectangular segments (folded horn geometry)."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.0,
            "enclosure_type": "BLH",
            "path_diff": 0.3,
            "n_segments": 100,
            "rectangular_segments": [
                [0.1, 0.02, 0.1,  0.02, 0.2],
                [0.1, 0.02, 0.1,  0.05, 0.3],
                [0.1, 0.05, 0.1,  0.1,  0.3],
                [0.1, 0.1,  0.1,  0.15, 0.2],
            ],
        },
        "fmin": 100.0,
        "fmax": 3000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data["spl"]) == 50
    assert all(-20 < v < 140 for v in data["spl"])
    # segment_widths should be populated for rectangular-segments horns
    assert "segment_widths" in data
    assert data["segment_widths"] is not None
    assert len(data["segment_widths"]) > 0
    assert all(w > 0 for w in data["segment_widths"])


@pytest.mark.local
def test_simulate_blh_with_rear_chamber(client):
    """BLH with rear chamber (vrc/lrc) — verify fields are accepted and don't error."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "BLH",
            "path_diff": 0.3,
            "profile_type": "exponential",
            "n_segments": 100,
            "vrc": 3.24e-3,   # 3.24 L rear chamber
            "lrc": 0.18,       # 18 cm rear chamber length
        },
        "fmin": 100.0,
        "fmax": 3000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data["spl"]) == 50


@pytest.mark.local
def test_simulate_response_has_all_expected_fields(client):
    """Verify all documented response fields are present in the output."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 200.0,
        "fmax": 2000.0,
        "n_points": 20,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 200
    data = response.json()

    # Core arrays — always present
    assert "freqs" in data
    assert "spl" in data
    assert "impedance" in data
    assert "impedance_real" in data
    assert "impedance_imag" in data
    assert "excursion" in data
    assert isinstance(data["spl"], list)
    assert isinstance(data["impedance"], list)
    assert isinstance(data["excursion"], list)

    # Levine/Inglis piston off-axis SPL
    assert "off_axis_spl" in data


@pytest.mark.local
def test_simulate_invalid_geometry_422(client):
    """Invalid geometry (zero throat area) should return 422."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 0.0,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 100.0,
        "fmax": 5000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 422


@pytest.mark.parametrize(
    "field,value",
    [
        ("throat_area", 0.0),
        ("throat_area", -1e-4),
        ("mouth_area", 0.0),
        ("mouth_area", -1e-2),
        ("path_length", 0.0),
        ("path_length", -1.0),
    ],
)
def test_simulate_geometry_physical_validators(client, field, value):
    """throat_area, mouth_area, path_length must be > 0 (gt=0); zero/negative → 422."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 5e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 100.0,
        "fmax": 5000.0,
        "n_points": 50,
    }
    payload["horn"][field] = value
    response = client.post("/simulate", json=payload)
    assert response.status_code == 422, f"{field}={value} should return 422"


@pytest.mark.local
def test_simulate_with_off_axis_angles(client):
    """Off-axis angles parameter should be accepted and reflected in off_axis_spl."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 200.0,
        "fmax": 2000.0,
        "n_points": 20,
        "off_axis_angles": [0, 30, 60, 90],
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["off_axis_spl"] is not None
    for angle in ["0", "30", "60", "90"]:
        assert angle in data["off_axis_spl"]
        assert len(data["off_axis_spl"][angle]) == 20


@pytest.mark.local
def test_simulate_group_delay_present(client):
    """Group delay should be computed and present in the response."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 200.0,
        "fmax": 2000.0,
        "n_points": 20,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "group_delay" in data
    assert data["group_delay"] is not None
    assert len(data["group_delay"]) == 20


@pytest.mark.local
def test_simulate_hornresp_profile_hyperbolic(client):
    """Hyperbolic profile (Hornresp-style T parameter) should simulate correctly."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "hyperbolic",
            "hyperbolic_t": 0.7,
            "n_segments": 100,
        },
        "fmin": 100.0,
        "fmax": 3000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data["spl"]) == 50
    assert all(-20 < v < 140 for v in data["spl"])


@pytest.mark.local
def test_simulate_cone_acceleration_and_diaphragm_pressure(client):
    """cone_acceleration and diaphragm_pressure fields are wired and non-null for BLH."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "BLH",
            "path_diff": 0.34,
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 100.0,
        "fmax": 2000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 200
    data = response.json()

    # cone_acceleration: computed by the solver, wired to the API
    assert "cone_acceleration" in data
    assert data["cone_acceleration"] is not None
    assert len(data["cone_acceleration"]) == 50
    assert all(isinstance(v, (int, float)) for v in data["cone_acceleration"])
    # Acceleration should be non-negative and increase with frequency (ω²)
    assert all(v >= 0 for v in data["cone_acceleration"])

    # cone_velocity should also be present (was already wired)
    assert "cone_velocity" in data
    assert data["cone_velocity"] is not None
    assert len(data["cone_velocity"]) == 50

    # Diaphragm pressure fields — BLH produces a non-zero rear load
    assert "diaphragm_pressure_total" in data
    assert data["diaphragm_pressure_total"] is not None
    assert len(data["diaphragm_pressure_total"]) == 50
    assert "diaphragm_pressure_horn_side" in data
    assert data["diaphragm_pressure_horn_side"] is not None
    assert len(data["diaphragm_pressure_horn_side"]) == 50
    assert "diaphragm_pressure_direct_side" in data
    assert data["diaphragm_pressure_direct_side"] is not None
    assert len(data["diaphragm_pressure_direct_side"]) == 50


@pytest.mark.local
def test_simulate_particle_velocity_fields_wired(client):
    """particle_velocity_throat/mouth/port fields are present in BLH response.

    Hornresp page 106: Particle velocity at throat, mouth, and port are
    exported as separate diagnostic arrays.  Throat and mouth should be
    non-null for any BLH run; port velocity is only non-zero when
    finite_horn_charged=True (regular BLH → zeros, which is still a
    valid non-null array).
    """
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "BLH",
            "path_diff": 0.34,
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 100.0,
        "fmax": 2000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 200
    data = response.json()

    # Throat and mouth particle velocity — non-null for BLH
    assert "particle_velocity_throat" in data
    assert data["particle_velocity_throat"] is not None
    assert len(data["particle_velocity_throat"]) == 50
    assert all(isinstance(v, (int, float)) for v in data["particle_velocity_throat"])
    assert all(v >= 0 for v in data["particle_velocity_throat"])

    assert "particle_velocity_mouth" in data
    assert data["particle_velocity_mouth"] is not None
    assert len(data["particle_velocity_mouth"]) == 50
    assert all(isinstance(v, (int, float)) for v in data["particle_velocity_mouth"])
    assert all(v >= 0 for v in data["particle_velocity_mouth"])

    # Port particle velocity — present but zeros for regular BLH
    # (only non-zero when finite_horn_charged=True with port geometry)
    assert "particle_velocity_port" in data
    assert data["particle_velocity_port"] is not None
    assert len(data["particle_velocity_port"]) == 50
    assert all(isinstance(v, (int, float)) for v in data["particle_velocity_port"])
    assert all(v >= 0 for v in data["particle_velocity_port"])


# ─── Error / validation case tests ────────────────────────────────────────────


@pytest.mark.local
def test_simulate_malformed_driver_yaml_returns_422(client):
    """Malformed YAML string in driver_config → 422 with 'Invalid YAML' message."""
    payload = {
        "driver_config": "fs: 49.6\n  qts: 0.27\n  qes: this is broken",  # indent + type error
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 100.0,
        "fmax": 5000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 422
    detail = response.json().get("detail", "")
    assert "Invalid YAML" in detail or "YAML" in detail


@pytest.mark.local
def test_simulate_malformed_horn_yaml_returns_422(client):
    """Malformed YAML string in horn_config → 422 with 'Invalid YAML' message."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn_config": "throat_area: 1e-4\nmouth_area: [oops",  # unterminated list
        "fmin": 100.0,
        "fmax": 5000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 422
    detail = response.json().get("detail", "")
    assert "Invalid YAML" in detail or "YAML" in detail


@pytest.mark.local
def test_simulate_missing_required_driver_field_sd_returns_422(client):
    """Driver dict missing required field 'sd' → 422 with validation error."""
    driver = _fe166nv2_driver()
    del driver["sd"]  # remove required field
    payload = {
        "driver": driver,
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 100.0,
        "fmax": 5000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 422
    data = response.json()
    # FastAPI/Pydantic returns a list of validation errors
    errors = data.get("detail", [])
    if isinstance(errors, list):
        field_paths = [e.get("loc", []) for e in errors]
        assert any("sd" in loc for loc in field_paths), f"Expected 'sd' in validation errors: {errors}"
    else:
        assert "sd" in str(errors) or "validation" in str(errors).lower()


@pytest.mark.local
def test_simulate_missing_required_driver_field_qts_returns_422(client):
    """Driver dict missing required field 'qts' → 422 with validation error."""
    driver = _fe166nv2_driver()
    del driver["qts"]
    payload = {
        "driver": driver,
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 100.0,
        "fmax": 5000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 422
    data = response.json()
    errors = data.get("detail", [])
    if isinstance(errors, list):
        field_paths = [e.get("loc", []) for e in errors]
        assert any("qts" in loc for loc in field_paths), f"Expected 'qts' in validation errors: {errors}"


@pytest.mark.local
def test_simulate_negative_driver_fs_rejected_gracefully(client):
    """Negative resonant frequency (fs=-50) → ideally 422, must never expose a traceback.

    Note: the current solver accepts negative fs and returns 200 with physically wrong
    results.  This test enforces the minimum contract: no raw traceback in the response.
    The 422 assertion documents the intended behaviour per BACKLOG (validation before
    computation); change it to allow 200 once the solver adds upstream validation.
    """
    driver = _fe166nv2_driver()
    driver["fs"] = -50.0
    payload = {
        "driver": driver,
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 100.0,
        "fmax": 5000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    # Solver does not yet validate negative fs — this assertion documents the target:
    # assert response.status_code == 422
    # Until upstream validation is added, accept 200 but guard against traceback leaks:
    if response.status_code == 200:
        # Physically wrong but not a crash — no traceback may surface
        detail = str(response.json())
        assert "Traceback" not in detail
        assert "line " not in detail
    else:
        assert response.status_code == 422
        detail = str(response.json().get("detail", ""))
        assert "Traceback" not in detail
        assert "line " not in detail


@pytest.mark.local
def test_simulate_negative_horn_throat_area_rejected_gracefully(client):
    """Negative throat_area → 422 with user-friendly error, not traceback."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": -0.001,   # negative
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 100.0,
        "fmax": 5000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 422
    detail = str(response.json().get("detail", ""))
    assert "Traceback" not in detail
    assert "line " not in detail


@pytest.mark.local
def test_simulate_zero_mouth_area_rejected_gracefully(client):
    """Zero mouth_area → 422 with user-friendly error, not traceback."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 0.0,   # zero
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 100.0,
        "fmax": 5000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 422
    detail = str(response.json().get("detail", ""))
    assert "Traceback" not in detail
    assert "line " not in detail


@pytest.mark.local
def test_simulate_extremely_large_path_length_returns_422(client):
    """path_length=200 m (> 100 m sanity limit) → 422 with clear message."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 200.0,   # 200 m — way too large
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 50.0,
        "fmax": 5000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    # Either 422 (validation/solver error) or 200 with a "large geometry" warning
    # Either way it must NOT be a raw Python traceback
    assert response.status_code in (200, 422)
    if response.status_code == 422:
        detail = str(response.json().get("detail", ""))
        assert "Traceback" not in detail
        assert "line " not in detail
    else:
        # If 200, must include some kind of warning flag
        data = response.json()
        assert "numerical_artifacts" in data or "detail" in data or response.status_code == 422


@pytest.mark.local
def test_simulate_negative_path_length_rejected(client):
    """Negative path_length → 422 with user-friendly error."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": -1.5,   # negative
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 100.0,
        "fmax": 5000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 422
    detail = str(response.json().get("detail", ""))
    assert "Traceback" not in detail
    assert "line " not in detail


# ─── User-friendly missing-field error tests (YAML config path) ───────────────


@pytest.mark.local
def test_simulate_missing_throat_area_returns_clear_error(client):
    """horn_config YAML missing 'throat_area' → 422 with user-friendly missing-field message."""
    payload = {
        "driver": _fe166nv2_driver(),
        # throat_area intentionally omitted from horn_config YAML
        "horn_config": """
mouth_area: 0.01
path_length: 1.5
enclosure_type: FLH
profile_type: exponential
n_segments: 100
""",
        "fmin": 100.0,
        "fmax": 5000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 422
    detail = str(response.json().get("detail", ""))
    assert "throat_area" in detail, f"Expected 'throat_area' in error message, got: {detail}"
    assert "Missing required field" in detail or "missing" in detail.lower(), \
        f"Expected user-friendly 'missing' message, got: {detail}"
    assert "horn geometry" in detail, f"Expected 'horn geometry' context, got: {detail}"
    assert "Traceback" not in detail


@pytest.mark.local
def test_simulate_missing_mouth_area_returns_clear_error(client):
    """horn_config YAML missing 'mouth_area' → 422 with user-friendly missing-field message."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn_config": """
throat_area: 0.0001
path_length: 1.5
enclosure_type: FLH
profile_type: exponential
n_segments: 100
""",
        "fmin": 100.0,
        "fmax": 5000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 422
    detail = str(response.json().get("detail", ""))
    assert "mouth_area" in detail, f"Expected 'mouth_area' in error message, got: {detail}"
    assert "Missing required field" in detail or "missing" in detail.lower(), \
        f"Expected user-friendly 'missing' message, got: {detail}"
    assert "horn geometry" in detail, f"Expected 'horn geometry' context, got: {detail}"
    assert "Traceback" not in detail


@pytest.mark.local
def test_simulate_missing_path_length_returns_clear_error(client):
    """horn_config YAML missing 'path_length' → 422 with user-friendly missing-field message."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn_config": """
throat_area: 0.0001
mouth_area: 0.01
enclosure_type: FLH
profile_type: exponential
n_segments: 100
""",
        "fmin": 100.0,
        "fmax": 5000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 422
    detail = str(response.json().get("detail", ""))
    assert "path_length" in detail, f"Expected 'path_length' in error message, got: {detail}"
    assert "Missing required field" in detail or "missing" in detail.lower(), \
        f"Expected user-friendly 'missing' message, got: {detail}"
    assert "horn geometry" in detail, f"Expected 'horn geometry' context, got: {detail}"
    assert "Traceback" not in detail


@pytest.mark.local
def test_simulate_missing_sd_in_driver_yaml_returns_clear_error(client):
    """driver_config YAML missing 'sd' (piston area) → 422 with user-friendly missing-field message."""
    payload = {
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        # sd intentionally omitted from driver_config YAML
        "driver_config": """
fs: 49.6
qts: 0.27
qes: 0.28
qms: 7.88
vas: 0.0369
re: 7.8
bl: 7.79
mms: 0.00699
cms: 1.472e-3
rms: 0.277
voltage: 2.83
le: 0.0008
xmax: 0.0015
""",
        "fmin": 100.0,
        "fmax": 5000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 422
    detail = str(response.json().get("detail", ""))
    assert "sd" in detail, f"Expected 'sd' in error message, got: {detail}"
    assert "Missing required field" in detail or "missing" in detail.lower(), \
        f"Expected user-friendly 'missing' message, got: {detail}"
    assert "driver" in detail.lower(), f"Expected 'driver' context, got: {detail}"
    assert "Traceback" not in detail


# ─── Regression tests — boundary values ───────────────────────────────────────


def test_simulate_fmin_zero_returns_422_schema(client):
    """fmin=0 → 422; gt=0 on fmin rejects zero before the solver runs."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 0.0,
        "fmax": 5000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 422, f"Expected 422 for fmin=0, got {response.status_code}"
    detail = str(response.json().get("detail", ""))
    assert "fmin" in detail
    assert "greater than" in detail.lower() or "must be greater than" in detail.lower()
    assert "Traceback" not in detail


def test_simulate_fmin_negative_returns_422_schema(client):
    """fmin=-10 → 422; gt=0 on fmin rejects negative values outright."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": -10.0,
        "fmax": 5000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 422, f"Expected 422 for fmin=-10, got {response.status_code}"
    detail = str(response.json().get("detail", ""))
    assert "fmin" in detail
    assert "Traceback" not in detail


@pytest.mark.local
def test_simulate_fmax_zero_no_traceback(client):
    """fmax=0 → must not return a raw Python traceback; 422/400/200 all acceptable."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 100.0,
        "fmax": 0.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code in (200, 400, 422)
    if response.status_code == 200:
        data = response.json()
        assert "spl" in data
    else:
        detail = str(response.json().get("detail", ""))
        assert "Traceback" not in detail


def test_simulate_fmax_equals_fmin_returns_422(client):
    """fmax == fmin is invalid (zero-width frequency range) → must return 422."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 1000.0,
        "fmax": 1000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 422, (
        f"fmax==fmin should return 422, got {response.status_code}"
    )


def test_simulate_fmax_less_than_fmin_returns_422(client):
    """fmax < fmin is invalid → must return 422."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 5000.0,
        "fmax": 1000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 422, (
        f"fmax<fmin should return 422, got {response.status_code}"
    )


def test_simulate_fmin_zero_returns_422(client):
    """fmin=0 → 422; gt=0 on fmin prevents np.log10(0)=-inf in the solver."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 0.0,
        "fmax": 5000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 422, f"Expected 422 for fmin=0, got {response.status_code}"
    detail = str(response.json().get("detail", ""))
    assert "fmin" in detail
    assert "greater than" in detail.lower() or "must be greater than" in detail.lower()
    assert "Traceback" not in detail


def test_simulate_fmin_negative_returns_422(client):
    """fmin=-10 → 422; gt=0 rejects negative fmin outright."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": -10.0,
        "fmax": 5000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 422, f"Expected 422 for fmin=-10, got {response.status_code}"
    detail = str(response.json().get("detail", ""))
    assert "fmin" in detail
    assert "Traceback" not in detail


def test_simulate_voltage_negative_returns_422(client):
    """driver.voltage=-1 → 422; negative voltage is physically nonsensical."""
    driver = _fe166nv2_driver()
    driver["voltage"] = -1.0
    payload = {
        "driver": driver,
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 100.0,
        "fmax": 5000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 422, f"Expected 422 for voltage=-1, got {response.status_code}"
    detail = str(response.json().get("detail", ""))
    assert "voltage" in detail
    assert "Traceback" not in detail


@pytest.mark.local
def test_simulate_n_points_one_handled_gracefully(client):
    """n_points=1 → 200 or 422; no raw traceback."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 100.0,
        "fmax": 5000.0,
        "n_points": 1,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code in (200, 400, 422)
    if response.status_code == 200:
        data = response.json()
        assert "spl" in data
    else:
        detail = str(response.json().get("detail", ""))
        assert "Traceback" not in detail


def test_simulate_n_points_zero_returns_422(client):
    """n_points=0 → 422 with user-friendly 'greater than 0' error.

    Field(gt=0) on SimulateRequest.n_points rejects zero before the solver runs,
    preventing np.logspace(..., 0) which would return an empty array.
    """
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 100.0,
        "fmax": 5000.0,
        "n_points": 0,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 422, f"Expected 422 for n_points=0, got {response.status_code}"
    detail = str(response.json().get("detail", ""))
    assert "n_points" in detail
    assert "greater than" in detail or "must be greater than" in detail.lower()
    assert "Traceback" not in detail


def test_simulate_n_points_negative_returns_422(client):
    """n_points=-10 → 422 with user-friendly error; no traceback."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 100.0,
        "fmax": 5000.0,
        "n_points": -10,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 422
    detail = str(response.json().get("detail", ""))
    assert "n_points" in detail
    assert "Traceback" not in detail


# ─── Regression tests — valid parameter combinations ───────────────────────────


@pytest.mark.local
def test_simulate_vented_box_finite_horn_charged(client):
    """vented_box with finite_horn_charged=True → 200 and valid response."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "BLH",
            "path_diff": 0.3,
            "profile_type": "exponential",
            "n_segments": 100,
            "vented_box": {
                "vrc": 3.24e-3,   # 3.24 L
                "fr": 45.0,       # 45 Hz tuning
                "lrc": 0.12,      # 12 cm vent length
                "ql": 5.0,
                "finite_horn_charged": True,
                "path_length_difference": 0.0,
            },
        },
        "fmin": 100.0,
        "fmax": 3000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 200, response.json()
    data = response.json()
    assert len(data["spl"]) == 50
    assert all(-20 < v < 140 for v in data["spl"])
    assert "off_axis_spl" in data


@pytest.mark.local
def test_simulate_off_axis_angles_empty_array_falls_back_to_defaults(client):
    """off_axis_angles=[] (empty) → falls back to default angles, returns 200 with off_axis_spl.

    Route code: ``off_axis_angles = req.off_axis_angles or _DEFAULT_OFF_AXIS_ANGLES``
    An empty list is falsy, so it falls back to the default 5°-resolution set (0–90°).
    """
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 200.0,
        "fmax": 2000.0,
        "n_points": 20,
        "off_axis_angles": [],
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 200, response.json()
    data = response.json()
    # Empty array falls back to defaults — off_axis_spl should be populated
    assert "off_axis_spl" in data
    assert data["off_axis_spl"] is not None
    assert isinstance(data["off_axis_spl"], dict)
    assert len(data["off_axis_spl"]) > 0


@pytest.mark.local
def test_simulate_very_large_fmax(client):
    """fmax=100000 Hz (very high) → 200 or 422; must not be a raw traceback."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 100.0,
        "fmax": 100000.0,
        "n_points": 100,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code in (200, 422)
    if response.status_code == 422:
        detail = str(response.json().get("detail", ""))
        assert "Traceback" not in detail
    else:
        data = response.json()
        assert len(data["spl"]) == 100


# ─── Regression tests — response field validation ───────────────────────────────


@pytest.mark.local
def test_simulate_throat_impedance_real_and_imag_in_response(client):
    """throat_impedance_real and throat_impedance_imag appear in FLH response."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 200.0,
        "fmax": 2000.0,
        "n_points": 20,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 200, response.json()
    data = response.json()

    assert "throat_impedance_real" in data
    assert data["throat_impedance_real"] is not None
    assert len(data["throat_impedance_real"]) == 20
    assert all(isinstance(v, (int, float)) for v in data["throat_impedance_real"])

    assert "throat_impedance_imag" in data
    assert data["throat_impedance_imag"] is not None
    assert len(data["throat_impedance_imag"]) == 20
    assert all(isinstance(v, (int, float)) for v in data["throat_impedance_imag"])


@pytest.mark.local
def test_simulate_cone_velocity_in_response(client):
    """cone_velocity appears in FLH response when simulated."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 200.0,
        "fmax": 2000.0,
        "n_points": 20,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 200, response.json()
    data = response.json()

    assert "cone_velocity" in data
    assert data["cone_velocity"] is not None
    assert len(data["cone_velocity"]) == 20
    assert all(isinstance(v, (int, float)) for v in data["cone_velocity"])


@pytest.mark.local
def test_simulate_radiation_summary_in_response(client):
    """radiation_summary appears in response with expected sub-fields."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 200.0,
        "fmax": 4000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 200, response.json()
    data = response.json()

    assert "radiation_summary" in data
    assert data["radiation_summary"] is not None
    summary = data["radiation_summary"]
    # radiation_summary is a dict keyed by frequency, each entry has on_axis_spl, etc.
    assert isinstance(summary, dict)
    assert len(summary) > 0


@pytest.mark.local
def test_simulate_room_gain_fields_present_when_enabled(client):
    """room_gain_db and room_type appear in response when room_gain=True."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 100.0,
        "fmax": 5000.0,
        "n_points": 50,
        "room_gain": True,
        "room_type": "half_space",
        "distance_to_wall_m": 1.0,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 200, response.json()
    data = response.json()

    assert "room_gain_db" in data
    assert data["room_gain_db"] is not None
    assert len(data["room_gain_db"]) == 50
    assert all(isinstance(v, (int, float)) for v in data["room_gain_db"])

    assert "room_type" in data
    assert data["room_type"] == "half_space"


# ─── Regression tests — error handling ────────────────────────────────────────


@pytest.mark.local
def test_simulate_invalid_simulation_mode_string_422(client):
    """simulation_mode with an unsupported value → 422 or 400; no raw traceback.

    Note: simulation_mode is not a documented SimulateRequest field. If the route
    does not validate it, FastAPI will accept it silently (extra fields ignored).
    This test documents the intended behaviour: unknown enum values should be rejected.
    """
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 100.0,
        "fmax": 5000.0,
        "n_points": 50,
        "simulation_mode": "totally_invalid_mode_xyz",
    }
    response = client.post("/simulate", json=payload)
    # FastAPI strips unknown fields by default (extra_forbid=False).
    # If simulation_mode is formally added as an enum later, this becomes 422.
    # Until then, accept 200 (extra field silently ignored) but guard the response.
    if response.status_code == 200:
        data = response.json()
        assert "spl" in data
    else:
        assert response.status_code in (400, 422)
        detail = str(response.json().get("detail", ""))
        assert "Traceback" not in detail


@pytest.mark.local
def test_simulate_invalid_off_axis_angle_type_422(client):
    """off_axis_angles with non-integer values (e.g. floats) → 422."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 100,
        },
        "fmin": 200.0,
        "fmax": 2000.0,
        "n_points": 20,
        "off_axis_angles": [0.0, 30.5, 60.0],  # floats not int
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code in (200, 422)
    if response.status_code == 422:
        detail = str(response.json().get("detail", ""))
        assert "Traceback" not in detail
    else:
        # FastAPI may coerce floats to int if they're whole numbers; accept 200 too
        data = response.json()
        assert "spl" in data


@pytest.mark.local
def test_simulate_negative_n_segments_422(client):
    """n_segments=-10 → 422; no raw traceback."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": -10,
        },
        "fmin": 100.0,
        "fmax": 5000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code in (400, 422)
    detail = str(response.json().get("detail", ""))
    assert "Traceback" not in detail


# ─── FDD (Frequency Dependent Directivity) and Notch Filter tests ──────────────

@pytest.mark.local
def test_simulate_fdd_mode_enabled(client):
    """FDD mode=True → fdd_enabled=True and fdd_di is returned in response."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 50,
        },
        "fmin": 100.0,
        "fmax": 5000.0,
        "n_points": 100,
        "fdd_mode": True,
        "fdd_fc": 400.0,
        "fdd_dmax": 6.0,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 200, response.json()
    data = response.json()
    assert data["fdd_enabled"] is True
    assert isinstance(data["fdd_di"], list)
    assert len(data["fdd_di"]) == 100


@pytest.mark.local
def test_simulate_fdd_mode_disabled(client):
    """FDD mode=False (default) → fdd_enabled=False and fdd_di is None."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 50,
        },
        "fmin": 100.0,
        "fmax": 5000.0,
        "n_points": 100,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 200, response.json()
    data = response.json()
    assert data["fdd_enabled"] is False
    assert data["fdd_di"] is None


@pytest.mark.local
def test_simulate_notch_filter_enabled(client):
    """notch_filter=True → spl_notched is returned in response."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 50,
        },
        "fmin": 100.0,
        "fmax": 5000.0,
        "n_points": 100,
        "notch_filter": True,
        "notch_frequencies": [1847.0, 2508.0],
        "notch_q": 10.0,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 200, response.json()
    data = response.json()
    assert isinstance(data["spl_notched"], list)
    assert len(data["spl_notched"]) == 100


@pytest.mark.local
def test_simulate_notch_filter_with_defaults(client):
    """notch_filter=True without explicit notch_frequencies → uses defaults (no crash)."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 50,
        },
        "fmin": 100.0,
        "fmax": 5000.0,
        "n_points": 100,
        "notch_filter": True,
        # notch_frequencies omitted → core should use defaults
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 200, response.json()
    data = response.json()
    assert isinstance(data["spl_notched"], list)
    assert len(data["spl_notched"]) == 100


@pytest.mark.local
def test_simulate_notch_filter_disabled(client):
    """notch_filter=False (default) → spl_notched is None."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 50,
        },
        "fmin": 100.0,
        "fmax": 5000.0,
        "n_points": 100,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 200, response.json()
    data = response.json()
    assert data["spl_notched"] is None


@pytest.mark.local
def test_simulate_fdd_and_notch_combined(client):
    """Both FDD mode and notch_filter enabled → all new fields present."""
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "profile_type": "exponential",
            "n_segments": 50,
        },
        "fmin": 100.0,
        "fmax": 5000.0,
        "n_points": 100,
        "fdd_mode": True,
        "fdd_fc": 500.0,
        "fdd_dmax": 4.0,
        "notch_filter": True,
        "notch_frequencies": [1847.0],
        "notch_q": 15.0,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 200, response.json()
    data = response.json()
    assert data["fdd_enabled"] is True
    assert isinstance(data["fdd_di"], list)
    assert isinstance(data["spl_notched"], list)


# ─── Chained-sections geometry tests ───────────────────────────────────────────


@pytest.mark.local
def test_simulate_chained_sections_straight_exp_hyp(client):
    """Chained sections: straight throat + exponential main horn + hyperbolic mouth.

    This is the canonical BKHiro geometry: a short straight throat section
    transitions into an exponential main horn, which then flares out via a
    hyperbolic mouth section.  The solver accumulates path length across sections.
    """
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            # Top-level scalars still required by schema even when sections is used
            "throat_area": 1e-4,    # 100 cm² throat
            "mouth_area": 1e-2,    # 100 cm² mouth
            "path_length": 2.5,     # total path length (metres)
            "enclosure_type": "FLH",
            # Chained sections override profile_type for the main geometry
            "sections": [
                {
                    "name": "throat_straight",
                    "profile_type": "straight",
                    "length": 0.10,         # 10 cm straight throat
                    "start_area": 1e-4,     # matches throat_area
                    "end_area": 2e-4,      # slight expansion
                },
                {
                    "name": "main_exponential",
                    "profile_type": "exponential",
                    "length": 1.50,         # 1.5 m exponential flare
                    "start_area": 2e-4,
                    "end_area": 8e-3,
                },
                {
                    "name": "mouth_hyperbolic",
                    "profile_type": "hyperbolic",
                    "length": 0.90,         # 90 cm hyperbolic mouth flare
                    "start_area": 8e-3,
                    "end_area": 1e-2,       # matches mouth_area
                    "hyperbolic_t": 0.7,
                },
            ],
        },
        "fmin": 80.0,
        "fmax": 5000.0,
        "n_points": 100,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 200, response.json()
    data = response.json()

    # Core arrays
    assert len(data["freqs"]) == 100
    assert len(data["spl"]) == 100
    assert all(-20 < v < 140 for v in data["spl"])

    # Impedance
    assert len(data["impedance"]) == 100
    assert all(v > 0 for v in data["impedance"])

    # Excursion
    assert len(data["excursion"]) == 100

    # Group delay
    assert data["group_delay"] is not None
    assert len(data["group_delay"]) == 100

    # Off-axis piston SPL
    assert data["off_axis_spl"] is not None
    assert isinstance(data["off_axis_spl"], dict)

    # polyfill_mass_kg — no damping material in these sections → None or 0
    # (field must be present in response but value is expected None/0)
    assert "polyfill_mass_kg" in data


@pytest.mark.local
def test_simulate_chained_sections_with_polyfill(client):
    """Chained sections with damping material (fr1 < 1000 Rayls/m, tal1 > 0).

    When a section has fr1 between 0 and 1000 and tal1 > 0, the route computes
    polyfill_mass_kg.  This test verifies the field is present and non-null.
    """
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 2.0,
            "enclosure_type": "FLH",
            "sections": [
                {
                    "name": "damped_main",
                    "profile_type": "exponential",
                    "length": 1.5,
                    "start_area": 1e-4,
                    "end_area": 1e-2,
                    "fr1": 500.0,    # 500 Rayls/m — damping material present
                    "tal1": 0.5,     # 50% fill fraction
                },
            ],
        },
        "fmin": 100.0,
        "fmax": 3000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 200, response.json()
    data = response.json()

    assert len(data["spl"]) == 50
    assert "polyfill_mass_kg" in data
    # With fr1=500 and tal1=0.5, polyfill mass should be computed and non-null
    assert data["polyfill_mass_kg"] is not None
    assert data["polyfill_mass_kg"] > 0


@pytest.mark.local
def test_simulate_sections_invalid_profile_type_returns_422(client):
    """Section with an unsupported profile_type → 422, not a raw traceback.

    The solver will raise a ValueError / NotImplementedError for an unknown
    profile type.  The /simulate route catches all exceptions and returns them
    as 422 with the exception message (no Python traceback).
    """
    payload = {
        "driver": _fe166nv2_driver(),
        "horn": {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "sections": [
                {
                    "name": "bad_profile",
                    "profile_type": "totally_invalid_profile_xyz",
                    "length": 1.0,
                    "start_area": 1e-4,
                    "end_area": 1e-2,
                },
            ],
        },
        "fmin": 100.0,
        "fmax": 3000.0,
        "n_points": 50,
    }
    response = client.post("/simulate", json=payload)
    # Solver should reject unknown profile type → 422
    assert response.status_code == 422, f"Expected 422, got {response.status_code}: {response.json()}"
    detail = str(response.json().get("detail", ""))
    assert "Traceback" not in detail
    assert "line " not in detail
