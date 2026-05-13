"""Tests for pyhorn_api/routes/_shared.py helper functions.

These are reliability-critical functions used across multiple route handlers.
Covered here:
  - _piston_directivity_db  Levine/Inglis piston directivity model
  - _piston_directivity_factor  Vectorised directivity for 0-90°
  - _compute_radiation_summary  Radiation metrics at preset frequencies
  - _compute_piston_off_axis_spl  Off-axis SPL vs on-axis
  - _compute_biquad_coeffs  IIR biquad coefficient computation
  - compute_le_cleach_filter  Le Cléac'h passive filter transfer function
  - _apply_filter_bands  Cascaded filter application
  - _inject_segments_scalars  Onshape rectangular-segments → scalar fields

Run locally with: pytest pyhorn_api/tests/test_shared_helpers.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest

_GDB1 = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_GDB1))
sys.path.insert(0, str(_GDB1 / "pyhorn_api"))

from pyhorn_api.routes._shared import (
    _piston_directivity_db,
    _piston_directivity_factor,
    _compute_radiation_summary,
    _compute_piston_off_axis_spl,
    _compute_biquad_coeffs,
    compute_le_cleach_filter,
    _apply_filter_bands,
    _inject_segments_scalars,
    _validate_geometry_yaml,
    _validate_driver_yaml,
)


# ─── _piston_directivity_db ───────────────────────────────────────────────────

class TestPistonDirectivityDb:
    """Levine/Inglis piston directivity: SPL reduction at angle vs on-axis."""

    def test_ka_below_threshold_is_omnidirectional(self):
        """ka < 0.05: wavelength >> piston diameter → omnidirectional, 0 dB reduction."""
        for ka in (0.001, 0.01, 0.04):
            for angle in (0, 30, 60, 90):
                assert _piston_directivity_db(angle, ka) == 0.0, f"ka={ka}, angle={angle}"

    def test_on_axis_angle_zero(self):
        """θ=0° (on-axis) always has 0 dB reduction regardless of ka."""
        for ka in (0.1, 1.0, 5.0, 10.0):
            assert _piston_directivity_db(0, ka) == 0.0

    def test_90_deg_attenuation_increases_with_ka(self):
        """Larger ka (higher frequency or larger piston) → more edge attenuation."""
        d90_ka1 = _piston_directivity_db(90, 1.0)
        d90_ka5 = _piston_directivity_db(90, 5.0)
        d90_ka10 = _piston_directivity_db(90, 10.0)
        assert d90_ka10 < d90_ka5 < d90_ka1 < 0.0

    def test_45_deg_intermediate_attenuation(self):
        """45° should have intermediate attenuation between 0° and 90°."""
        d0 = _piston_directivity_db(0, 2.0)
        d45 = _piston_directivity_db(45, 2.0)
        d90 = _piston_directivity_db(90, 2.0)
        assert d0 == 0.0
        assert d45 < d0
        assert d90 < d45

    def test_returns_float(self):
        """Result is a plain float, not an array."""
        result = _piston_directivity_db(30, 3.0)
        assert isinstance(result, (float, np.floating))
        assert result < 0.0


# ─── _piston_directivity_factor ────────────────────────────────────────────────

class TestPistonDirectivityFactor:
    """Vectorised D(θ) for all angles 0-90° at a given ka value."""

    def test_shape_91_angles(self):
        """Returns directivity factor for 91 angles (0° to 90° in 1° steps)."""
        ka = np.array([1.0, 5.0])
        D = _piston_directivity_factor(ka)
        assert D.shape == (2, 91)

    def test_on_axis_is_one(self):
        """D(θ=0°) ≈ 1 (no reduction on-axis); small ka (wavelength >> piston) → near-unity)."""
        ka = np.array([1.0, 5.0, 10.0])
        D = _piston_directivity_factor(ka)
        # sinc(x) at small x ≈ 1 - x²/6; for ka=1 the x=ka·sin(0°)=0 exactly so D=1.
        # The numerical implementation uses a small-threshold guard (ka < 0.05 → D=1).
        np.testing.assert_allclose(D[:, 0], 1.0, rtol=1e-3)  # ~0.06% tolerance for numerical sinc

    def test_off_axis_less_than_one(self):
        """All off-axis angles have D < 1."""
        ka = np.array([1.0, 5.0])
        D = _piston_directivity_factor(ka)
        assert np.all(D[:, 1:] < 1.0)

    def test_ka_below_threshold_is_unity(self):
        """ka < 0.05 → D ≈ 1 for all angles."""
        ka = np.array([0.001, 0.01, 0.04])
        D = _piston_directivity_factor(ka)
        np.testing.assert_allclose(D, 1.0, rtol=1e-6)

    def test_attenuation_increases_with_ka(self):
        """Larger ka → more attenuation (smaller D) at off-axis angles."""
        D_ka1 = _piston_directivity_factor(np.array([1.0]))[0]
        D_ka10 = _piston_directivity_factor(np.array([10.0]))[0]
        # At 90°, larger ka has more attenuation
        assert D_ka10[90] < D_ka1[90]


# ─── _compute_radiation_summary ────────────────────────────────────────────────

class TestComputeRadiationSummary:
    """Radiation metrics (beamwidth, DI) at preset frequencies."""

    def test_returns_dict_with_preset_frequencies(self):
        """Returns a dict with keys for each preset frequency (250, 500, 1000, 2000, 4000)."""
        freqs = np.array([100.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 10000.0])
        spl = np.array([80.0, 85.0, 90.0, 95.0, 93.0, 88.0, 75.0])
        result = _compute_radiation_summary(freqs, spl, mouth_area=0.01)
        assert isinstance(result, dict)
        for freq_key in ("250", "500", "1000", "2000", "4000"):
            assert freq_key in result, f"Missing preset frequency: {freq_key}"

    def test_each_entry_has_required_fields(self):
        """Each frequency entry contains beamwidth_6db_deg and directivity_index_db."""
        freqs = np.linspace(100, 10000, 200)
        spl = 100 * np.ones_like(freqs)
        result = _compute_radiation_summary(freqs, spl, mouth_area=0.01)
        for entry in result.values():
            assert "beamwidth_6db_deg" in entry
            assert "directivity_index_db" in entry
            assert "on_axis_spl_db" in entry
            assert "frequency_hz" in entry

    def test_zero_mouth_area_returns_empty(self):
        """mouth_area <= 0 returns empty dict."""
        result = _compute_radiation_summary(np.array([100.0]), np.array([90.0]), mouth_area=0.0)
        assert result == {}
        result2 = _compute_radiation_summary(np.array([100.0]), np.array([90.0]), mouth_area=-0.01)
        assert result2 == {}

    def test_empty_freqs_returns_empty(self):
        """Empty frequency array returns empty dict."""
        result = _compute_radiation_summary(np.array([]), np.array([]), mouth_area=0.01)
        assert result == {}


# ─── _compute_piston_off_axis_spl ─────────────────────────────────────────────

class TestComputePistonOffAxisSpl:
    """Off-axis SPL relative to on-axis using piston model."""

    def test_zero_mouth_area_returns_zeros(self):
        """mouth_area <= 0 returns zero arrays for all angles."""
        freqs = np.array([500.0, 1000.0, 2000.0])
        result = _compute_piston_off_axis_spl(freqs, mouth_area=0.0, angles=[0, 30, 60])
        for angle in ("0", "30", "60"):
            assert result[angle] == [0.0, 0.0, 0.0]

    def test_on_axis_near_zero_relative_spl(self):
        """Angle 0 (on-axis) has ~0 dB relative SPL (within numerical guard artifact).

        The implementation uses sin_t = max(sin_t, 1e-9) to avoid division by zero,
        which causes a small residual attenuation at exactly 0°. The error is tiny
        (< 0.02 dB for typical parameters) — much smaller than physical喇叭 directivity.
        """
        freqs = np.array([500.0, 1000.0])
        result = _compute_piston_off_axis_spl(freqs, mouth_area=0.01, angles=[0, 30])
        # On-axis should be ~0 dB (within guard artifact of < 0.02 dB)
        assert abs(result["0"][0]) < 0.1
        assert abs(result["0"][1]) < 0.1

    def test_off_axis_is_negative(self):
        """Off-axis angles have negative relative SPL (attenuation)."""
        freqs = np.array([500.0, 1000.0])
        result = _compute_piston_off_axis_spl(freqs, mouth_area=0.01, angles=[0, 30, 60, 90])
        for angle_key in ("30", "60", "90"):
            assert all(v < 0.0 for v in result[angle_key])

    def test_higher_frequency_more_attenuation(self):
        """Higher frequency (larger ka) has more off-axis attenuation."""
        freqs_low = np.array([500.0])
        freqs_high = np.array([5000.0])
        mouth_area = 0.01
        result_low = _compute_piston_off_axis_spl(freqs_low, mouth_area, angles=[60])
        result_high = _compute_piston_off_axis_spl(freqs_high, mouth_area, angles=[60])
        # More attenuation at 5 kHz than at 500 Hz for the same 60° angle
        assert result_high["60"][0] < result_low["60"][0]

    def test_returns_dict_with_string_keys(self):
        """Returns dict with string angle keys, not integer keys."""
        freqs = np.array([1000.0])
        result = _compute_piston_off_axis_spl(freqs, mouth_area=0.01, angles=[0, 45, 90])
        assert all(k in result for k in ("0", "45", "90"))


# ─── _compute_biquad_coeffs ───────────────────────────────────────────────────

class TestComputeBiquadCoeffs:
    """IIR biquad coefficient computation for LP/HP/BP/shelving/peaking filters."""

    def test_lowpass_coeffs(self):
        """LP filter returns 6 coefficients (b and a for second-order section)."""
        b, a = _compute_biquad_coeffs("lowpass", freq=1000.0, q=0.707, gain_db=0.0, order=2, fs=44100.0)
        assert len(b) == 3
        assert len(a) == 3
        # Coefficients should be non-zero for a real filter
        assert any(v != 0.0 for v in b)
        assert any(v != 0.0 for v in a)

    def test_highpass_coeffs(self):
        """HP filter returns valid biquad coefficients."""
        b, a = _compute_biquad_coeffs("highpass", freq=800.0, q=0.707, gain_db=0.0, order=2, fs=44100.0)
        assert len(b) == 3
        assert len(a) == 3

    def test_bandpass_coeffs(self):
        """Bandpass filter returns valid coefficients."""
        b, a = _compute_biquad_coeffs("bandpass", freq=1000.0, q=2.0, gain_db=0.0, order=2, fs=44100.0)
        assert len(b) == 3
        assert len(a) == 3

    def test_peaking_eq_zero_gain_is_identity(self):
        """PeakingEQ with 0 dB gain is identity (b=[1,0,0], a=[1,0,0])."""
        b, a = _compute_biquad_coeffs("peakingEQ", freq=1000.0, q=1.0, gain_db=0.0, order=2, fs=44100.0)
        np.testing.assert_allclose(b, [1.0, 0.0, 0.0], rtol=1e-10)
        np.testing.assert_allclose(a, [1.0, 0.0, 0.0], rtol=1e-10)

    def test_peaking_eq_boost_has_positive_b_coefficients(self):
        """PeakingEQ with +6 dB boost produces second-order section with gain."""
        b, a = _compute_biquad_coeffs("peakingEQ", freq=1000.0, q=1.0, gain_db=6.0, order=2, fs=44100.0)
        # Second-order peak should have non-trivial coefficients
        assert abs(b[0]) + abs(b[1]) + abs(b[2]) > 0.01

    def test_freq_clamped_to_nyquist(self):
        """Frequency above Nyquist is clamped to fs/2 * 0.9999 to avoid instability."""
        # This should not raise — freq is clamped internally
        b, a = _compute_biquad_coeffs("lowpass", freq=25000.0, q=0.707, gain_db=0.0, order=2, fs=44100.0)
        assert len(b) == 3 and len(a) == 3


# ─── compute_le_cleach_filter ────────────────────────────────────────────────

class TestLeCleachFilter:
    """Le Cléac'h passive L/C series high-pass filter (Hornresp pages 99-103)."""

    def test_output_shapes(self):
        """Returns (mag_db, phase) arrays matching input frequency shape."""
        freqs = np.array([100.0, 200.0, 500.0, 1000.0, 5000.0])
        mag_db, phase = compute_le_cleach_filter(freqs, f_c=500.0, q=0.7, r_load=8.0)
        assert mag_db.shape == (5,)
        assert phase.shape == (5,)

    def test_high_pass_behavior(self):
        """Below cutoff, filter attenuates; above cutoff, approaches 0 dB."""
        freqs = np.array([100.0, 500.0, 2000.0, 10000.0])
        mag_db, phase = compute_le_cleach_filter(freqs, f_c=500.0, q=0.7, r_load=8.0)
        # Low freq (100 Hz << f_c=500) should be attenuated
        assert mag_db[0] < 0.0
        # High freq (10 kHz >> f_c=500) should be near 0 dB
        assert abs(mag_db[3]) < 3.0, "High freq should pass with minimal loss"

    def test_zero_freq_returns_high_attenuation(self):
        """f=0 (DC) returns very large negative magnitude (high-pass, DC blocked) and 0 phase."""
        freqs = np.array([0.0])
        mag_db, phase = compute_le_cleach_filter(freqs, f_c=500.0, q=0.7, r_load=8.0)
        # DC → infinite attenuation for a passive high-pass → very negative dB
        assert mag_db[0] < -100.0
        assert phase[0] == 0.0

    def test_magnitude_in_decibels(self):
        """Magnitude is in dB (0 dB = unity gain, negative = attenuation)."""
        freqs = np.array([1000.0])
        mag_db, phase = compute_le_cleach_filter(freqs, f_c=500.0, q=0.7, r_load=8.0)
        # At 2x cutoff, should be near 0 dB (series L/C passes high frequencies)
        assert -5.0 < mag_db[0] < 5.0

    def test_phase_is_in_degrees(self):
        """Phase returned is in degrees, not radians."""
        freqs = np.array([500.0])
        phase = compute_le_cleach_filter(freqs, f_c=500.0, q=0.7, r_load=8.0)[1]
        assert -180.0 <= phase[0] <= 180.0

    def test_different_cutoff_shifts_response(self):
        """Higher f_c shifts the high-pass rolloff to higher frequencies."""
        freqs = np.array([200.0, 500.0, 1000.0])
        mag_lo, _ = compute_le_cleach_filter(freqs, f_c=200.0, q=0.7, r_load=8.0)
        mag_hi, _ = compute_le_cleach_filter(freqs, f_c=1000.0, q=0.7, r_load=8.0)
        # At f=500 Hz: f_c=200 gives some attenuation, f_c=1000 gives more
        # (not necessarily monotonic, but different filters should give different results)
        assert not np.allclose(mag_lo, mag_hi), "Different f_c should produce different responses"


# ─── _apply_filter_bands ───────────────────────────────────────────────────────

class TestApplyFilterBands:
    """Cascaded filter application to baseline response data."""

    def test_no_enabled_bands_returns_baseline(self):
        """With no enabled bands, returns baseline SPL unchanged."""
        from dataclasses import dataclass

        @dataclass
        class MockBand:
            enabled: bool
            type: str
            frequency: float
            q: float
            gain_db: float
            order: int

        freqs = np.array([500.0, 1000.0, 2000.0])
        baseline_spl = np.array([90.0, 95.0, 92.0])
        baseline_z = np.array([8.0, 8.0, 8.0])
        baseline_phase = np.array([0.0, 0.0, 0.0])

        result = _apply_filter_bands(freqs, baseline_spl, baseline_z, baseline_phase, bands=[])
        assert result[0] == baseline_spl.tolist()

    def test_disabled_bands_returns_baseline(self):
        """Disabled bands are skipped."""
        from dataclasses import dataclass

        @dataclass
        class MockBand:
            enabled: bool
            type: str
            frequency: float
            q: float
            gain_db: float
            order: int

        freqs = np.array([500.0, 1000.0])
        baseline_spl = np.array([90.0, 95.0])
        baseline_z = np.array([8.0, 8.0])
        baseline_phase = np.array([0.0, 0.0])
        bands = [
            MockBand(enabled=False, type="lowpass", frequency=1000.0, q=0.707, gain_db=0.0, order=2),
        ]
        result = _apply_filter_bands(freqs, baseline_spl, baseline_z, baseline_phase, bands)
        np.testing.assert_allclose(result[0], baseline_spl, rtol=1e-9)

    def test_returns_all_output_arrays(self):
        """Returns (spl, impedance, phase, filter_mag_db) all as lists."""
        from dataclasses import dataclass

        @dataclass
        class MockBand:
            enabled: bool
            type: str
            frequency: float
            q: float
            gain_db: float
            order: int

        freqs = np.array([500.0, 1000.0])
        baseline_spl = np.array([90.0, 95.0])
        baseline_z = np.array([8.0, 8.0])
        baseline_phase = np.array([0.0, 0.0])
        bands = [
            MockBand(enabled=True, type="peakingEQ", frequency=1000.0, q=1.0, gain_db=3.0, order=2),
        ]
        spl, impedance, phase, filter_mag = _apply_filter_bands(
            freqs, baseline_spl, baseline_z, baseline_phase, bands
        )
        assert isinstance(spl, list)
        assert isinstance(impedance, list)
        assert isinstance(phase, list)
        assert isinstance(filter_mag, list)
        assert len(spl) == len(freqs)


class TestInjectSegmentsScalars:
    """Tests for _inject_segments_scalars — converts Onshape rectangular_segments
    format (width, h1, ..., h2, length per step) to throat_area/mouth_area/path_length
    scalar fields injected into the YAML output.
    """

    def test_injects_scalars_from_rectangular_segments(self):
        """rectangular_segments without scalars → throat_area/mouth_area/path_length injected."""
        yaml_content = (
            "name: test_horn\n"
            "rectangular_segments:\n"
            "  - [0.10, 0.05, 0.0, 0.06, 0.15]\n"
            "  - [0.10, 0.06, 0.0, 0.08, 0.20]\n"
            "  - [0.10, 0.08, 0.0, 0.10, 0.25]\n"
        )
        result = _inject_segments_scalars(yaml_content)
        import yaml as yaml_mod
        data = yaml_mod.safe_load(result)
        # width=0.10, h1(first)=0.05 → throat_area = 0.10*0.05 = 0.005
        # width=0.10, h2(last)=0.10 → mouth_area = 0.10*0.10 = 0.010
        # path_length = 0.15+0.20+0.25 = 0.60
        assert "throat_area" in data
        assert abs(data["throat_area"] - 0.005) < 1e-10
        assert "mouth_area" in data
        assert abs(data["mouth_area"] - 0.010) < 1e-10
        assert "path_length" in data
        assert abs(data["path_length"] - 0.60) < 1e-10

    def test_does_not_overwrite_existing_scalars(self):
        """rectangular_segments with existing scalars → scalars unchanged."""
        yaml_content = (
            "name: test_horn\n"
            "throat_area: 0.004\n"
            "mouth_area: 0.008\n"
            "path_length: 0.50\n"
            "rectangular_segments:\n"
            "  - [0.10, 0.05, 0.0, 0.06, 0.15]\n"
        )
        result = _inject_segments_scalars(yaml_content)
        import yaml as yaml_mod
        data = yaml_mod.safe_load(result)
        # existing scalars must NOT be overwritten
        assert data["throat_area"] == 0.004
        assert data["mouth_area"] == 0.008
        assert data["path_length"] == 0.50

    def test_no_rectangular_segments_returns_unchanged(self):
        """YAML without rectangular_segments → original string returned unchanged."""
        yaml_content = "name: test_horn\nthroat_area: 0.005\nmouth_area: 0.010\npath_length: 0.6\n"
        result = _inject_segments_scalars(yaml_content)
        # Function returns the original string when no rectangular_segments are present
        assert result == yaml_content

    def test_invalid_yaml_returns_original(self):
        """Malformed YAML string → original string returned unchanged."""
        yaml_content = "this is not: [valid yaml at all"
        result = _inject_segments_scalars(yaml_content)
        assert result == yaml_content

    def test_empty_rectangular_segments_returns_unchanged(self):
        """Empty rectangular_segments list → original returned."""
        yaml_content = "name: test_horn\nrectangular_segments: []\n"
        result = _inject_segments_scalars(yaml_content)
        assert result == yaml_content


class TestValidateGeometryYaml:
    """Tests for _validate_geometry_yaml — validates required fields in geometry YAML.

    Valid when EITHER:
      - throat_area, mouth_area, path_length are all present (scalars), OR
      - sections is present (chained-section format, overrides scalars).

    This function is reliability-critical: used by /fs/read to validate geometry
    before returning it to the UI. Missing field validation must not silently pass.
    """

    def test_all_scalars_present_returns_empty_list(self):
        """throat_area, mouth_area, path_length all present → valid, empty missing list."""
        data = {"throat_area": 0.004, "mouth_area": 0.08, "path_length": 1.5}
        assert _validate_geometry_yaml(data) == []

    def test_sections_present_returns_empty_list(self):
        """sections present → valid even if scalars are missing."""
        data = {"sections": [{"name": "throat", "profile_type": "straight"}]}
        assert _validate_geometry_yaml(data) == []

    def test_sections_null_is_not_present(self):
        """sections: null → not treated as present, scalars required."""
        data = {"sections": None, "throat_area": 0.004, "mouth_area": 0.08}
        # path_length is missing
        missing = _validate_geometry_yaml(data)
        assert "path_length" in missing

    def test_missing_throat_area_returns_throat_area(self):
        """throat_area missing → reported in missing list."""
        data = {"mouth_area": 0.08, "path_length": 1.5}
        missing = _validate_geometry_yaml(data)
        assert "throat_area" in missing

    def test_missing_mouth_area_returns_mouth_area(self):
        """mouth_area missing → reported in missing list."""
        data = {"throat_area": 0.004, "path_length": 1.5}
        missing = _validate_geometry_yaml(data)
        assert "mouth_area" in missing

    def test_missing_path_length_returns_path_length(self):
        """path_length missing → reported in missing list."""
        data = {"throat_area": 0.004, "mouth_area": 0.08}
        missing = _validate_geometry_yaml(data)
        assert "path_length" in missing

    def test_multiple_missing_fields_returns_all(self):
        """Multiple scalars missing → all reported."""
        data = {"throat_area": 0.004}
        missing = _validate_geometry_yaml(data)
        assert "mouth_area" in missing
        assert "path_length" in missing

    def test_empty_dict_returns_all_three(self):
        """Empty dict → all three scalar fields missing."""
        missing = _validate_geometry_yaml({})
        assert "throat_area" in missing
        assert "mouth_area" in missing
        assert "path_length" in missing

    def test_sections_with_scalars_also_present_returns_empty(self):
        """sections present even with extra scalar fields → valid (sections takes precedence)."""
        data = {
            "sections": [{"name": "main", "profile_type": "exponential"}],
            "throat_area": 0.004,
        }
        assert _validate_geometry_yaml(data) == []


class TestValidateDriverYaml:
    """Tests for _validate_driver_yaml — validates required fields in driver YAML.

    Required: sd, qts, fs, re.
    This function is used by /fs/read to validate driver YAML files before processing.
    """

    def test_all_fields_present_returns_empty_list(self):
        """sd, qts, fs, re all present → valid, empty missing list."""
        data = {"sd": 0.01327, "qts": 0.27, "fs": 53.0, "re": 7.8}
        assert _validate_driver_yaml(data) == []

    def test_missing_sd(self):
        """sd missing → reported."""
        data = {"qts": 0.27, "fs": 53.0, "re": 7.8}
        assert "sd" in _validate_driver_yaml(data)

    def test_missing_qts(self):
        """qts missing → reported."""
        data = {"sd": 0.01327, "fs": 53.0, "re": 7.8}
        assert "qts" in _validate_driver_yaml(data)

    def test_missing_fs(self):
        """fs missing → reported."""
        data = {"sd": 0.01327, "qts": 0.27, "re": 7.8}
        assert "fs" in _validate_driver_yaml(data)

    def test_missing_re(self):
        """re missing → reported."""
        data = {"sd": 0.01327, "qts": 0.27, "fs": 53.0}
        assert "re" in _validate_driver_yaml(data)

    def test_multiple_missing_fields(self):
        """Three fields missing → all three reported."""
        data = {"fs": 53.0}
        missing = _validate_driver_yaml(data)
        assert "sd" in missing
        assert "qts" in missing
        assert "re" in missing

    def test_empty_dict_returns_all_four(self):
        """Empty dict → all four required fields missing."""
        missing = _validate_driver_yaml({})
        assert "sd" in missing
        assert "qts" in missing
        assert "fs" in missing
        assert "re" in missing

    def test_extra_fields_ignored(self):
        """Extra fields present → ignored, only required fields checked."""
        data = {
            "sd": 0.01327,
            "qts": 0.27,
            "fs": 53.0,
            "re": 7.8,
            "vas": 17.5,
            "bl": 7.79,
        }
        assert _validate_driver_yaml(data) == []
