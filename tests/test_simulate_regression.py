"""Regression tests for POST /simulate endpoint.

These tests verify the /simulate endpoint produces correct, well-formed responses
across the full output surface — required fields, validation errors, output field
shapes, frequency-boundary sanity, and horn-type differentiation.

Run locally with: pytest pyhorn_api/tests/test_simulate_regression.py -v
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


def _fe166nv2_driver():
    """Fostex FE166NV2 Thiele-Small parameters (SI units)."""
    return {
        "fs": 49.6,
        "qts": 0.27,
        "qes": 0.28,
        "qms": 7.88,
        "vas": 0.0369,
        "re": 7.8,
        "bl": 7.79,
        "mms": 0.00699,
        "cms": 1.472e-3,
        "rms": 0.277,
        "sd": 0.01327,
        "voltage": 2.83,
        "le": 0.8e-3,
        "xmax": 1.5e-3,
    }


def _flh_horn():
    return {
        "throat_area": 1e-4,
        "mouth_area": 1e-2,
        "path_length": 1.5,
        "enclosure_type": "FLH",
        "profile_type": "exponential",
        "n_segments": 100,
    }


def _blh_horn():
    return {
        "throat_area": 1e-4,
        "mouth_area": 1e-2,
        "path_length": 1.5,
        "enclosure_type": "BLH",
        "path_diff": 0.34,
        "profile_type": "exponential",
        "n_segments": 100,
    }


# ─── TestSimulateEndpointSmoke ───────────────────────────────────────────────


class TestSimulateEndpointSmoke:
    """Basic valid request returns 200 with all required fields present."""

    def test_basic_valid_request_returns_200(self, client):
        """A minimal valid FLH request returns HTTP 200."""
        payload = {
            "driver": _fe166nv2_driver(),
            "horn": _flh_horn(),
            "fmin": 100.0,
            "fmax": 5000.0,
            "n_points": 50,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 200, response.json()

    def test_required_fields_present(self, client):
        """Response contains the core required output fields."""
        payload = {
            "driver": _fe166nv2_driver(),
            "horn": _flh_horn(),
            "fmin": 100.0,
            "fmax": 2000.0,
            "n_points": 20,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 200
        data = response.json()

        # Required array fields
        assert "freqs" in data, "freqs must be present"
        assert "spl" in data, "spl must be present"
        assert "impedance" in data, "impedance must be present"
        assert "excursion" in data, "excursion must be present"

        # All arrays must be non-empty lists of numbers
        for field in ("freqs", "spl", "impedance", "excursion"):
            assert isinstance(data[field], list), f"{field} must be a list"
            assert len(data[field]) > 0, f"{field} must not be empty"
            assert all(isinstance(v, (int, float)) for v in data[field]), f"{field} must contain numbers"

    def test_frequencies_match_n_points(self, client):
        """The length of output arrays matches the requested n_points."""
        n_points = 37
        payload = {
            "driver": _fe166nv2_driver(),
            "horn": _flh_horn(),
            "fmin": 100.0,
            "fmax": 3000.0,
            "n_points": n_points,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert len(data["freqs"]) == n_points
        assert len(data["spl"]) == n_points
        assert len(data["impedance"]) == n_points

    def test_spl_in_sensible_range(self, client):
        """SPL values for a normal driver are in a physically plausible range."""
        payload = {
            "driver": _fe166nv2_driver(),
            "horn": _flh_horn(),
            "fmin": 100.0,
            "fmax": 5000.0,
            "n_points": 50,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert all(-30 < v < 140 for v in data["spl"]), "SPL values must be in a plausible range"

    def test_impedance_is_non_negative(self, client):
        """Impedance magnitude must be non-negative."""
        payload = {
            "driver": _fe166nv2_driver(),
            "horn": _flh_horn(),
            "fmin": 100.0,
            "fmax": 5000.0,
            "n_points": 50,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert all(v >= 0 for v in data["impedance"]), "Impedance magnitude must be >= 0"


# ─── TestSimulateEndpointValidation ─────────────────────────────────────────


class TestSimulateEndpointValidation:
    """Invalid requests return HTTP 422 with descriptive detail messages."""

    def test_missing_driver_returns_422(self, client):
        """Request with no driver field → 422."""
        payload = {
            "horn": _flh_horn(),
            "fmin": 100.0,
            "fmax": 5000.0,
            "n_points": 50,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 422

    def test_missing_horn_returns_422(self, client):
        """Request with no horn field → 422."""
        payload = {
            "driver": _fe166nv2_driver(),
            "fmin": 100.0,
            "fmax": 5000.0,
            "n_points": 50,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 422

    def test_missing_required_driver_field_sd_returns_422(self, client):
        """Driver dict missing required 'sd' field → 422 with validation error."""
        driver = _fe166nv2_driver()
        del driver["sd"]
        payload = {
            "driver": driver,
            "horn": _flh_horn(),
            "fmin": 100.0,
            "fmax": 5000.0,
            "n_points": 50,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 422
        detail = str(response.json().get("detail", ""))
        assert "Traceback" not in detail, "Must not expose raw Python traceback"

    def test_missing_required_driver_field_qts_returns_422(self, client):
        """Driver dict missing required 'qts' field → 422."""
        driver = _fe166nv2_driver()
        del driver["qts"]
        payload = {
            "driver": driver,
            "horn": _flh_horn(),
            "fmin": 100.0,
            "fmax": 5000.0,
            "n_points": 50,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 422

    def test_negative_fs_returns_422_or_no_traceback(self, client):
        """Negative resonant frequency must not produce a raw traceback.

        The solver may or may not validate this upstream; either way the
        response must be a clean JSON error, never a Python traceback.
        """
        driver = _fe166nv2_driver()
        driver["fs"] = -50.0
        payload = {
            "driver": driver,
            "horn": _flh_horn(),
            "fmin": 100.0,
            "fmax": 5000.0,
            "n_points": 50,
        }
        response = client.post("/simulate", json=payload)
        # Either 422 (ideal) or 200 with no traceback in body
        assert response.status_code in (200, 422)
        detail = str(response.json())
        assert "Traceback" not in detail
        assert "line " not in detail

    def test_zero_throat_area_returns_422(self, client):
        """Zero throat_area → 422 with no traceback."""
        payload = {
            "driver": _fe166nv2_driver(),
            "horn": {**_flh_horn(), "throat_area": 0.0},
            "fmin": 100.0,
            "fmax": 5000.0,
            "n_points": 50,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 422
        detail = str(response.json().get("detail", ""))
        assert "Traceback" not in detail

    def test_negative_throat_area_returns_422(self, client):
        """Negative throat_area → 422 with no traceback."""
        payload = {
            "driver": _fe166nv2_driver(),
            "horn": {**_flh_horn(), "throat_area": -1e-4},
            "fmin": 100.0,
            "fmax": 5000.0,
            "n_points": 50,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 422
        detail = str(response.json().get("detail", ""))
        assert "Traceback" not in detail

    def test_zero_mouth_area_returns_422(self, client):
        """Zero mouth_area → 422 with no traceback."""
        payload = {
            "driver": _fe166nv2_driver(),
            "horn": {**_flh_horn(), "mouth_area": 0.0},
            "fmin": 100.0,
            "fmax": 5000.0,
            "n_points": 50,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 422
        detail = str(response.json().get("detail", ""))
        assert "Traceback" not in detail

    def test_mouth_area_smaller_than_throat_no_traceback(self, client):
        """mouth_area < throat_area is a physically impossible horn.

        The solver currently accepts this (returns 200); the key contract is that
        it must NOT return a raw Python traceback.  This test documents the
        current behaviour — change the assertion to 422 once the solver adds
        upstream validation.
        """
        payload = {
            "driver": _fe166nv2_driver(),
            "horn": {**_flh_horn(), "throat_area": 1e-2, "mouth_area": 1e-4},
            "fmin": 100.0,
            "fmax": 5000.0,
            "n_points": 50,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code in (200, 422)
        if response.status_code == 200:
            # If solver tolerates it, result must still be valid JSON with no traceback
            detail = str(response.json())
            assert "Traceback" not in detail

    def test_malformed_driver_yaml_returns_422(self, client):
        """driver_config with invalid YAML string → 422."""
        payload = {
            "driver_config": "fs: 49.6\n  qts: [broken",
            "horn": _flh_horn(),
            "fmin": 100.0,
            "fmax": 5000.0,
            "n_points": 50,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 422
        detail = str(response.json().get("detail", ""))
        assert "Traceback" not in detail

    def test_malformed_horn_yaml_returns_422(self, client):
        """horn_config with invalid YAML string → 422."""
        payload = {
            "driver": _fe166nv2_driver(),
            "horn_config": "throat_area: 1e-4\nmouth_area: [broken",
            "fmin": 100.0,
            "fmax": 5000.0,
            "n_points": 50,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 422
        detail = str(response.json().get("detail", ""))
        assert "Traceback" not in detail

    def test_negative_path_length_returns_422(self, client):
        """Negative path_length → 422 with no traceback."""
        payload = {
            "driver": _fe166nv2_driver(),
            "horn": {**_flh_horn(), "path_length": -1.5},
            "fmin": 100.0,
            "fmax": 5000.0,
            "n_points": 50,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 422
        detail = str(response.json().get("detail", ""))
        assert "Traceback" not in detail


# ─── TestSimulateEndpointOutputs ────────────────────────────────────────────


class TestSimulateEndpointOutputs:
    """Verify ALL documented output fields are present and well-formed."""

    def test_spl_array_of_floats(self, client):
        """spl is an array of floats, same length as frequencies."""
        payload = {
            "driver": _fe166nv2_driver(),
            "horn": _flh_horn(),
            "fmin": 100.0,
            "fmax": 2000.0,
            "n_points": 30,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert len(data["spl"]) == len(data["freqs"])
        assert all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in data["spl"])

    def test_impedance_arrays(self, client):
        """impedance, impedance_real, impedance_imag are all present and same length."""
        payload = {
            "driver": _fe166nv2_driver(),
            "horn": _flh_horn(),
            "fmin": 100.0,
            "fmax": 2000.0,
            "n_points": 30,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 200
        data = response.json()

        for field in ("impedance", "impedance_real", "impedance_imag"):
            assert field in data, f"{field} must be present"
            assert isinstance(data[field], list), f"{field} must be a list"
            assert len(data[field]) == len(data["freqs"]), f"{field} length must match freqs"

    def test_group_delay_is_present_and_finite(self, client):
        """group_delay is present and all values are finite (no NaN/Inf)."""
        payload = {
            "driver": _fe166nv2_driver(),
            "horn": _flh_horn(),
            "fmin": 100.0,
            "fmax": 2000.0,
            "n_points": 30,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 200
        data = response.json()

        assert "group_delay" in data, "group_delay must be present"
        assert isinstance(data["group_delay"], list)
        assert len(data["group_delay"]) == len(data["freqs"])
        for v in data["group_delay"]:
            assert np.isfinite(v), f"group_delay value {v} must be finite"

    def test_phase_degrees_present_and_finite(self, client):
        """phase_degrees (or phase_deg) is present and all values are finite."""
        payload = {
            "driver": _fe166nv2_driver(),
            "horn": _flh_horn(),
            "fmin": 100.0,
            "fmax": 2000.0,
            "n_points": 30,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 200
        data = response.json()

        # API may return phase_degrees or phase_deg
        phase = data.get("phase_degrees") or data.get("phase_deg")
        assert phase is not None, "phase_degrees (or phase_deg) must be present"
        assert isinstance(phase, list)
        assert len(phase) == len(data["freqs"])
        for v in phase:
            assert np.isfinite(v), f"phase value {v} must be finite"

    def test_cone_velocity_present_for_blh(self, client):
        """cone_velocity is present and non-null for a BLH run."""
        payload = {
            "driver": _fe166nv2_driver(),
            "horn": _blh_horn(),
            "fmin": 100.0,
            "fmax": 2000.0,
            "n_points": 30,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 200
        data = response.json()

        assert "cone_velocity" in data
        assert data["cone_velocity"] is not None, "cone_velocity must be non-null for BLH"
        assert isinstance(data["cone_velocity"], list)
        assert len(data["cone_velocity"]) == len(data["freqs"])
        for v in data["cone_velocity"]:
            assert isinstance(v, (int, float)) and not isinstance(v, bool)

    def test_cone_acceleration_present_for_blh(self, client):
        """cone_acceleration is present and non-null for a BLH run."""
        payload = {
            "driver": _fe166nv2_driver(),
            "horn": _blh_horn(),
            "fmin": 100.0,
            "fmax": 2000.0,
            "n_points": 30,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 200
        data = response.json()

        assert "cone_acceleration" in data
        assert data["cone_acceleration"] is not None, "cone_acceleration must be non-null for BLH"
        assert isinstance(data["cone_acceleration"], list)
        assert len(data["cone_acceleration"]) == len(data["freqs"])
        # Acceleration should be non-negative (always positive in practice for a working driver)
        assert all(v >= 0 for v in data["cone_acceleration"])

    def test_efficiency_pct_is_present(self, client):
        """efficiency_pct is present (may be null depending on solver configuration)."""
        payload = {
            "driver": _fe166nv2_driver(),
            "horn": _flh_horn(),
            "fmin": 100.0,
            "fmax": 2000.0,
            "n_points": 30,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 200
        data = response.json()

        assert "efficiency_pct" in data, "efficiency_pct field must be present"
        # If present and non-null, must be a list of correct length
        if data["efficiency_pct"] is not None:
            assert isinstance(data["efficiency_pct"], list)
            assert len(data["efficiency_pct"]) == len(data["freqs"])

    def test_radiation_summary_present_when_off_axis_requested(self, client):
        """radiation_summary is present in the response when off_axis_angles are requested."""
        payload = {
            "driver": _fe166nv2_driver(),
            "horn": _flh_horn(),
            "fmin": 100.0,
            "fmax": 2000.0,
            "n_points": 30,
            "off_axis_angles": [0, 30, 60, 90],
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 200
        data = response.json()

        assert "radiation_summary" in data, "radiation_summary must be present when off_axis_angles are requested"
        assert data["radiation_summary"] is not None

    def test_off_axis_spl_structure_when_requested(self, client):
        """off_axis_spl is a dict mapping angle (str) → list[float] when angles are requested."""
        angles = [0, 30, 60]
        payload = {
            "driver": _fe166nv2_driver(),
            "horn": _flh_horn(),
            "fmin": 100.0,
            "fmax": 2000.0,
            "n_points": 20,
            "off_axis_angles": angles,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 200
        data = response.json()

        assert "off_axis_spl" in data
        assert data["off_axis_spl"] is not None
        off_axis = data["off_axis_spl"]
        assert isinstance(off_axis, dict), "off_axis_spl must be a dict"
        for angle in angles:
            key = str(angle)
            assert key in off_axis, f"off_axis_spl must have key '{key}'"
            assert isinstance(off_axis[key], list), f"off_axis_spl['{key}'] must be a list"
            assert len(off_axis[key]) == len(data["freqs"]), (
                f"off_axis_spl['{key}'] length must match freqs"
            )

    def test_ib_spl_present(self, client):
        """ib_spl (infinite-baffle SPL) is present and same length as freqs."""
        payload = {
            "driver": _fe166nv2_driver(),
            "horn": _flh_horn(),
            "fmin": 100.0,
            "fmax": 2000.0,
            "n_points": 30,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 200
        data = response.json()

        assert "ib_spl" in data
        assert data["ib_spl"] is not None
        assert isinstance(data["ib_spl"], list)
        assert len(data["ib_spl"]) == len(data["freqs"])


# ─── TestSimulateEndpointFrequencyRange ──────────────────────────────────────


class TestSimulateEndpointFrequencyRange:
    """Verify output respects frequency bounds with no NaN/Inf at extremes."""

    def test_no_nan_in_spl_at_boundaries(self, client):
        """SPL array contains no NaN values at any frequency, including boundaries."""
        payload = {
            "driver": _fe166nv2_driver(),
            "horn": _flh_horn(),
            "fmin": 20.0,
            "fmax": 20000.0,
            "n_points": 100,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 200
        data = response.json()

        assert not any(np.isnan(v) for v in data["spl"]), "spl must not contain NaN"
        assert not any(np.isinf(v) for v in data["spl"]), "spl must not contain Inf"

    def test_no_nan_in_impedance_at_boundaries(self, client):
        """Impedance array contains no NaN values at any frequency."""
        payload = {
            "driver": _fe166nv2_driver(),
            "horn": _flh_horn(),
            "fmin": 20.0,
            "fmax": 20000.0,
            "n_points": 100,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 200
        data = response.json()

        assert not any(np.isnan(v) for v in data["impedance"]), "impedance must not contain NaN"
        assert not any(np.isinf(v) for v in data["impedance"]), "impedance must not contain Inf"

    def test_no_nan_in_group_delay_at_boundaries(self, client):
        """group_delay contains no NaN values at full-range frequency boundaries."""
        payload = {
            "driver": _fe166nv2_driver(),
            "horn": _flh_horn(),
            "fmin": 20.0,
            "fmax": 20000.0,
            "n_points": 100,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 200
        data = response.json()

        gd = data["group_delay"]
        if gd:
            assert not any(np.isnan(v) for v in gd), "group_delay must not contain NaN"
            assert not any(np.isinf(v) for v in gd), "group_delay must not contain Inf"

    def test_frequencies_span_requested_range(self, client):
        """Output frequencies span the full [fmin, fmax] range requested."""
        fmin, fmax = 80.0, 8000.0
        payload = {
            "driver": _fe166nv2_driver(),
            "horn": _flh_horn(),
            "fmin": fmin,
            "fmax": fmax,
            "n_points": 50,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 200
        data = response.json()

        freqs = np.array(data["freqs"])
        assert freqs[0] >= fmin * 0.99, f"First frequency {freqs[0]} should be near fmin {fmin}"
        assert freqs[-1] <= fmax * 1.01, f"Last frequency {freqs[-1]} should be near fmax {fmax}"
        assert all(freqs[i] <= freqs[i + 1] for i in range(len(freqs) - 1)), "freqs must be sorted ascending"

    def test_spl_at_very_low_frequency_is_finite(self, client):
        """SPL remains finite (not NaN/Inf) at 20 Hz — the most challenging boundary."""
        payload = {
            "driver": _fe166nv2_driver(),
            "horn": _flh_horn(),
            "fmin": 20.0,
            "fmax": 100.0,
            "n_points": 20,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 200
        data = response.json()

        assert all(np.isfinite(v) for v in data["spl"]), "SPL must be finite at very low frequencies"
        assert all(np.isfinite(v) for v in data["impedance"]), "Impedance must be finite at very low frequencies"


# ─── TestSimulateEndpointHornTypes ────────────────────────────────────────────


class TestSimulateEndpointHornTypes:
    """BLH and FLH modes produce detectably different acoustic responses."""

    def test_blh_and_flh_produce_different_spl(self, client):
        """BLH and FLH horns with identical driver params must produce detectably different SPL.

        The two enclosure types load the driver differently (back-loaded vs front-loaded),
        which produces measurably different bass extension and SPL shape.
        We verify the RMS difference between the two responses exceeds 0.5 dB.
        """
        common = {
            "driver": _fe166nv2_driver(),
            "fmin": 60.0,
            "fmax": 500.0,
            "n_points": 50,
        }

        flh_payload = {**common, "horn": _flh_horn()}
        blh_payload = {**common, "horn": _blh_horn()}

        flh_resp = client.post("/simulate", json=flh_payload)
        blh_resp = client.post("/simulate", json=blh_payload)

        assert flh_resp.status_code == 200
        assert blh_resp.status_code == 200

        flh_spl = np.array(flh_resp.json()["spl"])
        blh_spl = np.array(blh_resp.json()["spl"])

        rms_diff = np.sqrt(np.mean((flh_spl - blh_spl) ** 2))
        assert rms_diff > 0.5, (
            f"BLH and FLH SPL must differ by more than 0.5 dB RMS "
            f"(got {rms_diff:.3f} dB). "
            "If they are nearly identical, the enclosure type is not being applied."
        )

    def test_blh_has_rear_chamber_response_components(self, client):
        """BLH response includes rear-chamber-dependent fields (cone_velocity, cone_acceleration).

        FLH does not have a back-load, so these fields may be null or absent;
        BLH must have them non-null.
        """
        common = {
            "driver": _fe166nv2_driver(),
            "fmin": 100.0,
            "fmax": 2000.0,
            "n_points": 30,
        }

        flh_resp = client.post("/simulate", json={**common, "horn": _flh_horn()})
        blh_resp = client.post("/simulate", json={**common, "horn": _blh_horn()})

        assert flh_resp.status_code == 200
        assert blh_resp.status_code == 200

        flh_data = flh_resp.json()
        blh_data = blh_resp.json()

        # BLH must have cone_velocity non-null; FLH may or may not
        assert blh_data["cone_velocity"] is not None, "BLH must have non-null cone_velocity"
        assert blh_data["cone_acceleration"] is not None, "BLH must have non-null cone_acceleration"

        # Both responses should still be valid SPL arrays
        assert all(np.isfinite(v) for v in flh_data["spl"])
        assert all(np.isfinite(v) for v in blh_data["spl"])

    def test_hyperbolic_blh_vs_exponential_blh_differ(self, client):
        """Two BLH runs with different profile types (hyperbolic vs exponential) differ.

        The flare function affects the horn's character, so SPL responses must differ.
        """
        common = {
            "driver": _fe166nv2_driver(),
            "fmin": 100.0,
            "fmax": 3000.0,
            "n_points": 50,
        }

        exp_horn = {**_blh_horn(), "profile_type": "exponential"}
        hyp_horn = {**_blh_horn(), "profile_type": "hyperbolic", "hyperbolic_t": 0.5}

        exp_resp = client.post("/simulate", json={**common, "horn": exp_horn})
        hyp_resp = client.post("/simulate", json={**common, "horn": hyp_horn})

        assert exp_resp.status_code == 200
        assert hyp_resp.status_code == 200

        exp_spl = np.array(exp_resp.json()["spl"])
        hyp_spl = np.array(hyp_resp.json()["spl"])

        rms_diff = np.sqrt(np.mean((exp_spl - hyp_spl) ** 2))
        assert rms_diff > 0.3, (
            f"Exponential and hyperbolic BLH SPL must differ by more than 0.3 dB RMS "
            f"(got {rms_diff:.3f} dB). "
            "If nearly identical, profile type is not being applied."
        )


# ─── TestPolyfillMass ─────────────────────────────────────────────────────────

class TestPolyfillMass:
    """Tests for the polyfill_mass_kg field (Hornresp pages 73-74).

    Sections with fr1 > 0 and fr1 < 1000 Rayls/m (damping material present)
    and tal1 > 0 contribute to the total polyfill mass.
    mass = sum(volume × tal1 × 15 kg/m³) where volume = (start_area+end_area)/2 × length.
    """

    def test_polyfill_mass_null_when_no_sections(self, client):
        """A horn without sections (legacy profile_type) returns polyfill_mass_kg = null."""
        payload = {
            "driver": _fe166nv2_driver(),
            "horn": _flh_horn(),
            "fmin": 100.0,
            "fmax": 2000.0,
            "n_points": 20,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "polyfill_mass_kg" in data
        assert data["polyfill_mass_kg"] is None, (
            "polyfill_mass_kg must be null when no sections are defined"
        )

    def test_polyfill_mass_null_when_no_damping_material(self, client):
        """Sections with fr1=0 (no damping) return polyfill_mass_kg = null."""
        horn_with_sections = {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "n_segments": 10,
            "sections": [
                {
                    "name": "seg1",
                    "profile_type": "straight",
                    "length": 0.5,
                    "start_area": 1e-4,
                    "end_area": 5e-3,
                    "fr1": 0.0,  # no damping material
                    "tal1": 0.0,
                },
                {
                    "name": "seg2",
                    "profile_type": "straight",
                    "length": 1.0,
                    "start_area": 5e-3,
                    "end_area": 1e-2,
                    "fr1": 0.0,
                    "tal1": 0.0,
                },
            ],
        }
        payload = {
            "driver": _fe166nv2_driver(),
            "horn": horn_with_sections,
            "fmin": 100.0,
            "fmax": 2000.0,
            "n_points": 20,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "polyfill_mass_kg" in data
        assert data["polyfill_mass_kg"] is None, (
            "polyfill_mass_kg must be null when no section has fr1 in (0, 1000) and tal1 > 0"
        )

    def test_polyfill_mass_positive_with_damping_material(self, client):
        """Sections with fr1=500 Rayls/m and tal1=0.5 produce a positive polyfill mass.

        Expected mass for the test geometry:
          seg1: volume = (1e-4 + 5e-3)/2 × 0.5 = 0.001275 m³
          seg2: volume = (5e-3 + 1e-2)/2 × 1.0 = 0.0075 m³
          total volume = 0.008775 m³
          mass = 0.008775 × 0.5 × 15 = 0.0658125 kg
        """
        horn_with_damping = {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 1.5,
            "enclosure_type": "FLH",
            "n_segments": 10,
            "sections": [
                {
                    "name": "seg1",
                    "profile_type": "straight",
                    "length": 0.5,
                    "start_area": 1e-4,
                    "end_area": 5e-3,
                    "fr1": 500.0,  # damping material present
                    "tal1": 0.5,
                },
                {
                    "name": "seg2",
                    "profile_type": "straight",
                    "length": 1.0,
                    "start_area": 5e-3,
                    "end_area": 1e-2,
                    "fr1": 500.0,
                    "tal1": 0.5,
                },
            ],
        }
        payload = {
            "driver": _fe166nv2_driver(),
            "horn": horn_with_damping,
            "fmin": 100.0,
            "fmax": 2000.0,
            "n_points": 20,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "polyfill_mass_kg" in data
        assert data["polyfill_mass_kg"] is not None, (
            "polyfill_mass_kg must not be null when sections have fr1=500, tal1=0.5"
        )
        assert isinstance(data["polyfill_mass_kg"], (int, float)), (
            "polyfill_mass_kg must be a number"
        )
        assert data["polyfill_mass_kg"] > 0, (
            "polyfill_mass_kg must be positive when damping material is present"
        )
        # Check approximate value (within 20% tolerance for discretisation differences)
        expected_mass = 0.0658125  # kg
        assert abs(data["polyfill_mass_kg"] - expected_mass) / expected_mass < 0.2, (
            f"polyfill_mass_kg={data['polyfill_mass_kg']:.4f} differs >20% from expected {expected_mass:.4f} kg"
        )

    def test_polyfill_mass_null_when_fr1_above_1000(self, client):
        """Sections with fr1 >= 1000 (too resistive / not polyfill) return null."""
        horn_high_resistivity = {
            "throat_area": 1e-4,
            "mouth_area": 1e-2,
            "path_length": 0.5,
            "enclosure_type": "FLH",
            "n_segments": 10,
            "sections": [
                {
                    "name": "seg1",
                    "profile_type": "straight",
                    "length": 0.5,
                    "start_area": 1e-4,
                    "end_area": 1e-2,
                    "fr1": 2000.0,  # fr1 >= 1000: not counted as polyfill
                    "tal1": 0.5,
                },
            ],
        }
        payload = {
            "driver": _fe166nv2_driver(),
            "horn": horn_high_resistivity,
            "fmin": 100.0,
            "fmax": 2000.0,
            "n_points": 20,
        }
        response = client.post("/simulate", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data.get("polyfill_mass_kg") is None, (
            "polyfill_mass_kg must be null when fr1 >= 1000 Rayls/m"
        )
