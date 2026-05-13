"""API tests for Filter Wizard endpoints: /filter/apply, /filter/from-yaml."""

import numpy as np
import pytest


# ── TestClient must be imported with the right Python context ──────────────────
# The server.py sets up sys.path to find pyhorn_core. We replicate that here.
import sys
from pathlib import Path

_PYHORN_ROOT = Path(__file__).resolve().parent.parent.parent  # = /Users/guillaume/pyhorn  (moved to pyhorn_api/tests)
sys.path.insert(0, str(_GDB1))
sys.path.insert(0, str(_GDB1 / "pyhorn_ui"))

from fastapi.testclient import TestClient
from pyhorn_ui.server import app


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def flat_response():
    """A flat 90 dB SPL baseline response: 50 points 100–5000 Hz."""
    return {
        "frequencies": list(np.linspace(100, 5000, 50)),
        "baseline_spl": [90.0] * 50,
        "baseline_impedance": [8.0] * 50,
        "baseline_phase": [0.0] * 50,
    }


@pytest.fixture
def realistic_response():
    """A realistic horn SPL curve with roll-off at both ends."""
    freqs = np.linspace(50, 10000, 200)
    spl = 90 - 20 * np.log10(freqs / 1000)  # simple -20dB/decade rolloff
    return {
        "frequencies": freqs.tolist(),
        "baseline_spl": spl.tolist(),
        "baseline_impedance": [8.0] * len(freqs),
        "baseline_phase": (-45 * np.log10(freqs / 1000)).tolist(),
    }


# ── POST /filter/apply ─────────────────────────────────────────────────────────

class TestFilterApply:
    def test_returns_200_with_valid_request(self, client, flat_response):
        payload = {**flat_response, "filter_bands": []}
        resp = client.post("/filter/apply", json=payload)
        assert resp.status_code == 200

    def test_response_has_required_keys(self, client, flat_response):
        payload = {**flat_response, "filter_bands": []}
        data = client.post("/filter/apply", json=payload).json()
        assert {"filtered_spl", "filtered_impedance", "filtered_phase", "filter_magnitude_db"} == set(data.keys())

    def test_empty_bands_identity_filter(self, client, flat_response):
        """No filter bands → output equals baseline."""
        payload = {**flat_response, "filter_bands": []}
        data = client.post("/filter/apply", json=payload).json()
        assert data["filtered_spl"] == flat_response["baseline_spl"]
        assert data["filter_magnitude_db"] == [0.0] * len(flat_response["frequencies"])

    def test_disabled_band_identity_filter(self, client, flat_response):
        """A disabled band should have zero effect."""
        payload = {
            **flat_response,
            "filter_bands": [
                {"type": "lowpass", "frequency": 1000, "q": 0.7, "gain_db": 0, "order": 2, "enabled": False}
            ],
        }
        data = client.post("/filter/apply", json=payload).json()
        assert data["filtered_spl"] == flat_response["baseline_spl"]

    def test_lowpass_reduces_high_frequency_spl(self, client, flat_response):
        """LP at 2 kHz should reduce SPL at 5 kHz."""
        payload = {
            **flat_response,
            "filter_bands": [
                {"type": "lowpass", "frequency": 2000, "q": 0.7, "gain_db": 0, "order": 2, "enabled": True}
            ],
        }
        data = client.post("/filter/apply", json=payload).json()
        # At 5 kHz (well above 2 kHz cutoff), LP should attenuate
        idx_5k = flat_response["frequencies"].index(
            max(f for f in flat_response["frequencies"] if f <= 5100)
        )
        assert data["filtered_spl"][idx_5k] < flat_response["baseline_spl"][idx_5k] - 3

    def test_highpass_changes_phase(self, client, flat_response):
        """HP filter should change the phase relative to baseline (0 deg)."""
        payload = {
            **flat_response,
            "filter_bands": [
                {"type": "highpass", "frequency": 200, "q": 0.7, "gain_db": 0, "order": 2, "enabled": True}
            ],
        }
        data = client.post("/filter/apply", json=payload).json()
        # Phase should change from baseline (0 deg) for a highpass filter
        phase_changes = [abs(p) for p in data["filtered_phase"]]
        assert max(phase_changes) > 1, "HP filter should alter phase from 0 deg baseline"

    def test_peaking_eq_exact_gain(self, client):
        """Peaking EQ at 1 kHz with +6 dB should add exactly ~+6 dB at that frequency."""
        freqs = [800, 900, 1000, 1100, 1200]
        spl = [90.0] * len(freqs)
        payload = {
            "frequencies": freqs,
            "baseline_spl": spl,
            "baseline_impedance": [8.0] * len(freqs),
            "baseline_phase": [0.0] * len(freqs),
            "filter_bands": [
                {"type": "peaking_eq", "frequency": 1000, "q": 1.4, "gain_db": 6, "order": 2, "enabled": True}
            ],
        }
        data = client.post("/filter/apply", json=payload).json()
        idx_1k = freqs.index(1000)
        assert data["filtered_spl"][idx_1k] == pytest.approx(96.0, abs=0.5)

    def test_notch_filter_attenuates(self, client):
        """Notch filter at 1 kHz should reduce SPL at that frequency."""
        freqs = list(np.linspace(500, 2000, 50))
        spl = [90.0] * len(freqs)
        payload = {
            "frequencies": freqs,
            "baseline_spl": spl,
            "baseline_impedance": [8.0] * len(freqs),
            "baseline_phase": [0.0] * len(freqs),
            "filter_bands": [
                {"type": "peaking_eq", "frequency": 1000, "q": 10, "gain_db": -20, "order": 2, "enabled": True}
            ],
        }
        data = client.post("/filter/apply", json=payload).json()
        idx_1k = min(range(len(freqs)), key=lambda i: abs(freqs[i] - 1000))
        assert data["filtered_spl"][idx_1k] < 75  # significant notch

    def test_multiple_bands_cascade(self, client, flat_response):
        """HP (200 Hz) + LP (4000 Hz) together should roll off both ends."""
        payload = {
            **flat_response,
            "filter_bands": [
                {"type": "highpass", "frequency": 200, "q": 0.7, "gain_db": 0, "order": 2, "enabled": True},
                {"type": "lowpass", "frequency": 4000, "q": 0.7, "gain_db": 0, "order": 2, "enabled": True},
            ],
        }
        data = client.post("/filter/apply", json=payload).json()
        # Both ends should be attenuated
        assert data["filtered_spl"][0] < flat_response["baseline_spl"][0] - 3
        assert data["filtered_spl"][-1] < flat_response["baseline_spl"][-1] - 3

    def test_mismatched_array_lengths_422(self, client, flat_response):
        """Mismatched array lengths should return 422."""
        payload = {**flat_response, "baseline_spl": [90.0] * 49}  # 1 short
        resp = client.post("/filter/apply", json=payload)
        assert resp.status_code == 422

    def test_single_frequency_point_422(self, client, flat_response):
        """Single frequency point should return 422."""
        payload = {
            "frequencies": [1000.0],
            "baseline_spl": [90.0],
            "baseline_impedance": [8.0],
            "baseline_phase": [0.0],
            "filter_bands": [],
        }
        resp = client.post("/filter/apply", json=payload)
        assert resp.status_code == 422

    def test_filter_magnitude_db_length_matches_freqs(self, client, flat_response):
        """filter_magnitude_db array should have same length as input frequencies."""
        payload = {**flat_response, "filter_bands": []}
        data = client.post("/filter/apply", json=payload).json()
        assert len(data["filter_magnitude_db"]) == len(flat_response["frequencies"])

    def test_realistic_response_with_lowpass(self, client, realistic_response):
        """LP filter on a realistic response: SPL should decrease above cutoff."""
        payload = {
            **realistic_response,
            "filter_bands": [
                {"type": "lowpass", "frequency": 3000, "q": 0.7, "gain_db": 0, "order": 2, "enabled": True}
            ],
        }
        data = client.post("/filter/apply", json=payload).json()
        # Above 3 kHz, filtered should be lower than baseline
        above_3k = [i for i, f in enumerate(realistic_response["frequencies"]) if f > 3500]
        for i in above_3k[:5]:
            assert data["filtered_spl"][i] < realistic_response["baseline_spl"][i]

    def test_le_cleach_filter_attenuates_low_freq(self, client):
        """Le Cléac'h filter attenuates at frequencies well below its fc (resonance at fc)."""
        # Use a wider frequency range that includes very low frequencies
        freqs = list(np.linspace(20, 500, 50))
        spl = [90.0] * len(freqs)
        payload = {
            "frequencies": freqs,
            "baseline_spl": spl,
            "baseline_impedance": [8.0] * len(freqs),
            "baseline_phase": [0.0] * len(freqs),
            "filter_bands": [
                {"type": "le_cleach", "frequency": 100, "q": 0.7, "gain_db": 0, "order": 2, "enabled": True}
            ],
        }
        data = client.post("/filter/apply", json=payload).json()
        # At 30 Hz (well below fc), Le Cléac'h should strongly attenuate
        idx_30 = min(range(len(freqs)), key=lambda i: abs(freqs[i] - 30))
        assert data["filtered_spl"][idx_30] < 80, "Le Cléac'h should attenuate well below fc"


class TestFilterApplyErrors:
    """Error-case tests for POST /filter/apply — validation and bad input."""

    def test_missing_frequencies_key_returns_422(self, client, flat_response):
        payload = {
            "baseline_spl": flat_response["baseline_spl"],
            "baseline_impedance": flat_response["baseline_impedance"],
            "baseline_phase": flat_response["baseline_phase"],
            "filter_bands": [{"type": "lowpass", "frequency": 1000, "q": 0.7, "order": 2, "enabled": True}],
        }
        resp = client.post("/filter/apply", json=payload)
        assert resp.status_code == 422

    def test_missing_baseline_spl_key_returns_422(self, client, flat_response):
        payload = {
            "frequencies": flat_response["frequencies"],
            "baseline_impedance": flat_response["baseline_impedance"],
            "baseline_phase": flat_response["baseline_phase"],
            "filter_bands": [{"type": "lowpass", "frequency": 1000, "q": 0.7, "order": 2, "enabled": True}],
        }
        resp = client.post("/filter/apply", json=payload)
        assert resp.status_code == 422

    def test_empty_frequencies_array_returns_422(self, client):
        payload = {
            "frequencies": [],
            "baseline_spl": [],
            "baseline_impedance": [],
            "baseline_phase": [],
            "filter_bands": [{"type": "lowpass", "frequency": 1000, "q": 0.7, "order": 2, "enabled": True}],
        }
        resp = client.post("/filter/apply", json=payload)
        assert resp.status_code == 422

    def test_empty_baseline_spl_array_returns_422(self, client):
        payload = {
            "frequencies": [100.0, 500.0, 1000.0],
            "baseline_spl": [],
            "baseline_impedance": [8.0, 8.0, 8.0],
            "baseline_phase": [0.0, 0.0, 0.0],
            "filter_bands": [{"type": "lowpass", "frequency": 1000, "q": 0.7, "order": 2, "enabled": True}],
        }
        resp = client.post("/filter/apply", json=payload)
        assert resp.status_code == 422

    def test_invalid_filter_type_returns_422(self, client, flat_response):
        payload = {
            **flat_response,
            "filter_bands": [{"type": "BOGUS_TYPE", "frequency": 1000, "q": 0.7, "order": 2, "enabled": True}],
        }
        resp = client.post("/filter/apply", json=payload)
        assert resp.status_code == 422
        assert "BOGUS_TYPE" in str(resp.json())

    def test_negative_frequency_in_filter_band_returns_422(self, client, flat_response):
        payload = {
            **flat_response,
            "filter_bands": [{"type": "lowpass", "frequency": -500, "q": 0.7, "order": 2, "enabled": True}],
        }
        resp = client.post("/filter/apply", json=payload)
        assert resp.status_code == 422

    def test_zero_q_in_filter_band_returns_422(self, client, flat_response):
        payload = {
            **flat_response,
            "filter_bands": [{"type": "peaking_eq", "frequency": 1000, "q": 0, "gain_db": 3, "order": 2, "enabled": True}],
        }
        resp = client.post("/filter/apply", json=payload)
        assert resp.status_code == 422

    def test_negative_q_in_filter_band_returns_422(self, client, flat_response):
        payload = {
            **flat_response,
            "filter_bands": [{"type": "peaking_eq", "frequency": 1000, "q": -1.5, "gain_db": 3, "order": 2, "enabled": True}],
        }
        resp = client.post("/filter/apply", json=payload)
        assert resp.status_code == 422

    def test_filter_bands_not_a_list_returns_422(self, client, flat_response):
        payload = {
            **flat_response,
            "filter_bands": {"type": "lowpass", "frequency": 1000, "q": 0.7, "order": 2, "enabled": True},
        }
        resp = client.post("/filter/apply", json=payload)
        assert resp.status_code == 422

    def test_order_zero_returns_422(self, client, flat_response):
        """order=0 should be rejected (ge=1 in schema)."""
        payload = {
            **flat_response,
            "filter_bands": [{"type": "lowpass", "frequency": 1000, "q": 0.7, "order": 0, "enabled": True}],
        }
        resp = client.post("/filter/apply", json=payload)
        assert resp.status_code == 422

    def test_order_exceeds_max_returns_422(self, client, flat_response):
        """order=5 should be rejected (le=4 in schema)."""
        payload = {
            **flat_response,
            "filter_bands": [{"type": "lowpass", "frequency": 1000, "q": 0.7, "order": 5, "enabled": True}],
        }
        resp = client.post("/filter/apply", json=payload)
        assert resp.status_code == 422


# ── POST /filter/from-yaml ──────────────────────────────────────────────────────

class TestFilterFromYaml:
    """Tests for POST /filter/from-yaml — parse filter bands from a YAML file."""

    FREQS   = [100.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0]
    SPL     = [80.0,  90.0,  95.0,   93.0,   88.0,   75.0]
    IMP     = [8.0,   8.1,   8.5,    9.0,    10.0,   12.0]
    PHASE   = [0.0,  -30.0, -60.0,  -90.0,  -120.0, -150.0]

    def test_returns_filtered_response(self, client, tmp_path):
        """Basic smoke test: LP filter + peaking EQ returns all expected keys."""
        yaml_file = tmp_path / "filters.yaml"
        import yaml
        yaml_file.write_text(yaml.dump({
            "filter_bands": [
                {"type": "lowpass", "frequency": 4000, "q": 0.7, "order": 2, "enabled": True},
                {"type": "peaking_eq", "frequency": 1000, "q": 1.0, "gain_db": 6.0, "order": 2, "enabled": True},
            ]
        }))
        resp = client.post("/filter/from-yaml", json={
            "yaml_path": str(yaml_file),
            "frequencies": self.FREQS,
            "baseline_spl": self.SPL,
            "baseline_impedance": self.IMP,
            "baseline_phase": self.PHASE,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert set(data.keys()) == {
            "filtered_spl", "filtered_impedance", "filtered_phase",
            "filter_magnitude_db", "bands_applied",
        }
        assert data["bands_applied"] == 2
        assert len(data["filtered_spl"]) == len(self.FREQS)

    def test_lowpass_attenuates_high_frequency(self, client, tmp_path):
        """8 kHz should be strongly attenuated by a 4 kHz LP filter."""
        yaml_file = tmp_path / "lp.yaml"
        import yaml
        yaml_file.write_text(yaml.dump({
            "filter_bands": [{"type": "lowpass", "frequency": 4000, "q": 0.7, "order": 2, "enabled": True}]
        }))
        resp = client.post("/filter/from-yaml", json={
            "yaml_path": str(yaml_file),
            "frequencies": self.FREQS,
            "baseline_spl": self.SPL,
            "baseline_impedance": self.IMP,
            "baseline_phase": self.PHASE,
        })
        assert resp.status_code == 200
        # 8 kHz should be at least 6 dB down from baseline
        assert resp.json()["filter_magnitude_db"][-1] < -6.0

    def test_peaking_eq_boost_at_center_freq(self, client, tmp_path):
        """Peaking EQ +6 dB at 1 kHz should give ~+6 dB around 1 kHz."""
        yaml_file = tmp_path / "eq.yaml"
        import yaml
        yaml_file.write_text(yaml.dump({
            "filter_bands": [{"type": "peaking_eq", "frequency": 1000, "q": 1.0, "gain_db": 6.0, "order": 2, "enabled": True}]
        }))
        resp = client.post("/filter/from-yaml", json={
            "yaml_path": str(yaml_file),
            "frequencies": self.FREQS,
            "baseline_spl": self.SPL,
            "baseline_impedance": self.IMP,
            "baseline_phase": self.PHASE,
        })
        assert resp.status_code == 200
        # At 1 kHz (index 2) the boost should be close to +6 dB
        boost_at_1k = resp.json()["filter_magnitude_db"][2]
        assert 5.0 < boost_at_1k < 7.0, f"Expected ~+6 dB, got {boost_at_1k:.2f}"

    def test_file_not_found_returns_404(self, client):
        """Non-existent YAML path should return 404."""
        resp = client.post("/filter/from-yaml", json={
            "yaml_path": "/Users/guillaume/pyhorn/does_not_exist.yaml",
            "frequencies": self.FREQS,
            "baseline_spl": self.SPL,
            "baseline_impedance": self.IMP,
            "baseline_phase": self.PHASE,
        })
        assert resp.status_code == 404

    def test_empty_bands_returns_422(self, client, tmp_path):
        """YAML with empty filter_bands should return 422."""
        yaml_file = tmp_path / "empty.yaml"
        import yaml
        yaml_file.write_text(yaml.dump({"filter_bands": []}))
        resp = client.post("/filter/from-yaml", json={
            "yaml_path": str(yaml_file),
            "frequencies": self.FREQS,
            "baseline_spl": self.SPL,
            "baseline_impedance": self.IMP,
            "baseline_phase": self.PHASE,
        })
        assert resp.status_code == 422

    def test_path_traversal_blocked(self, client):
        """Path traversal '..' in yaml_path should return 400."""
        resp = client.post("/filter/from-yaml", json={
            "yaml_path": "/Users/guillaume/pyhorn/../etc/passwd",
            "frequencies": self.FREQS,
            "baseline_spl": self.SPL,
            "baseline_impedance": self.IMP,
            "baseline_phase": self.PHASE,
        })
        assert resp.status_code == 400

    def test_bands_applied_count_excludes_disabled(self, client, tmp_path):
        """bands_applied should count only enabled bands."""
        yaml_file = tmp_path / "mixed.yaml"
        import yaml
        yaml_file.write_text(yaml.dump({
            "filter_bands": [
                {"type": "lowpass", "frequency": 4000, "q": 0.7, "order": 2, "enabled": True},
                {"type": "peaking_eq", "frequency": 1000, "q": 1.0, "gain_db": 3.0, "order": 2, "enabled": False},
            ]
        }))
        resp = client.post("/filter/from-yaml", json={
            "yaml_path": str(yaml_file),
            "frequencies": self.FREQS,
            "baseline_spl": self.SPL,
            "baseline_impedance": self.IMP,
            "baseline_phase": self.PHASE,
        })
        assert resp.status_code == 200
        assert resp.json()["bands_applied"] == 1  # only the enabled LP band


class TestFilterFromYaml:
    VALID_FILTER_YAML = """\
filter_bands:
  - type: "lowpass"
    frequency: 2000
    q: 0.7
    order: 2
    enabled: true
  - type: "peaking_eq"
    frequency: 2500
    q: 1.4
    gain_db: 3.0
    order: 2
    enabled: true
"""

    YAML_WITH_DISABLED_BAND = """\
filter_bands:
  - type: "lowpass"
    frequency: 2000
    q: 0.7
    order: 2
    enabled: true
  - type: "highpass"
    frequency: 200
    q: 0.7
    order: 2
    enabled: false
"""

    def test_returns_200_with_valid_yaml(self, client, flat_response, tmp_path):
        yaml_file = tmp_path / "filter.yaml"
        yaml_file.write_text(self.VALID_FILTER_YAML)

        payload = {
            "yaml_path": str(yaml_file),
            **flat_response,
        }
        resp = client.post("/filter/from-yaml", json=payload)
        assert resp.status_code == 200

    def test_response_has_required_keys(self, client, flat_response, tmp_path):
        yaml_file = tmp_path / "filter.yaml"
        yaml_file.write_text(self.VALID_FILTER_YAML)

        payload = {
            "yaml_path": str(yaml_file),
            **flat_response,
        }
        data = client.post("/filter/from-yaml", json=payload).json()
        assert {"filtered_spl", "filtered_impedance", "filtered_phase",
                "filter_magnitude_db", "bands_applied"} == set(data.keys())

    def test_lowpass_filter_reduces_high_frequency_spl(self, client, flat_response, tmp_path):
        yaml_file = tmp_path / "lp.yaml"
        yaml_file.write_text("""\
filter_bands:
  - type: "lowpass"
    frequency: 2000
    q: 0.7
    order: 2
    enabled: true
""")
        payload = {
            "yaml_path": str(yaml_file),
            **flat_response,
        }
        data = client.post("/filter/from-yaml", json=payload).json()
        # At 5 kHz (well above 2 kHz cutoff), LP should attenuate
        idx_5k = flat_response["frequencies"].index(
            max(f for f in flat_response["frequencies"] if f <= 5100)
        )
        assert data["filtered_spl"][idx_5k] < flat_response["baseline_spl"][idx_5k] - 3

    def test_bands_applied_count_correct(self, client, flat_response, tmp_path):
        yaml_file = tmp_path / "filter.yaml"
        yaml_file.write_text(self.VALID_FILTER_YAML)

        payload = {
            "yaml_path": str(yaml_file),
            **flat_response,
        }
        data = client.post("/filter/from-yaml", json=payload).json()
        assert data["bands_applied"] == 2  # both bands enabled

    def test_disabled_band_not_counted(self, client, flat_response, tmp_path):
        yaml_file = tmp_path / "filter.yaml"
        yaml_file.write_text(self.YAML_WITH_DISABLED_BAND)

        payload = {
            "yaml_path": str(yaml_file),
            **flat_response,
        }
        data = client.post("/filter/from-yaml", json=payload).json()
        assert data["bands_applied"] == 1  # only the enabled LP band

    def test_file_not_found_returns_404(self, client, flat_response):
        payload = {
            "yaml_path": "/nonexistent/path/filter.yaml",
            **flat_response,
        }
        resp = client.post("/filter/from-yaml", json=payload)
        assert resp.status_code == 404

    def test_path_traversal_blocked(self, client, flat_response):
        """Path traversal patterns (..) must be rejected with 400."""
        payload = {
            "yaml_path": "../etc/passwd",
            **flat_response,
        }
        resp = client.post("/filter/from-yaml", json=payload)
        assert resp.status_code == 400
        assert "must not contain '..'" in resp.json()["detail"]

    def test_yaml_missing_filter_bands_returns_422(self, client, flat_response, tmp_path):
        yaml_file = tmp_path / "no_bands.yaml"
        yaml_file.write_text("some_key: value\n")

        payload = {
            "yaml_path": str(yaml_file),
            **flat_response,
        }
        resp = client.post("/filter/from-yaml", json=payload)
        assert resp.status_code == 422

    def test_yaml_empty_filter_bands_returns_422(self, client, flat_response, tmp_path):
        yaml_file = tmp_path / "empty_bands.yaml"
        yaml_file.write_text("filter_bands: []\n")

        payload = {
            "yaml_path": str(yaml_file),
            **flat_response,
        }
        resp = client.post("/filter/from-yaml", json=payload)
        assert resp.status_code == 422

    def test_malformed_yaml_returns_400(self, client, flat_response, tmp_path):
        yaml_file = tmp_path / "bad.yaml"
        yaml_file.write_text("filter_bands:\n  - type: [invalid yaml\n")

        payload = {
            "yaml_path": str(yaml_file),
            **flat_response,
        }
        resp = client.post("/filter/from-yaml", json=payload)
        assert resp.status_code == 400
        assert "Failed to parse YAML" in resp.json()["detail"]

    def test_mismatched_array_lengths_returns_422(self, client, flat_response, tmp_path):
        yaml_file = tmp_path / "filter.yaml"
        yaml_file.write_text(self.VALID_FILTER_YAML)

        payload = {
            "yaml_path": str(yaml_file),
            "frequencies": list(np.linspace(100, 5000, 50)),
            "baseline_spl": [90.0] * 30,   # intentionally wrong length
            "baseline_impedance": [8.0] * 50,
            "baseline_phase": [0.0] * 50,
        }
        resp = client.post("/filter/from-yaml", json=payload)
        assert resp.status_code == 422


# ── Error-case tests for POST /filter/from-yaml (band parameter validation) ──

import yaml as _yaml

_BASE_YAML_PAYLOAD = {
    "frequencies": [100.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0],
    "baseline_spl": [80.0] * 6,
    "baseline_impedance": [8.0] * 6,
    "baseline_phase": [0.0] * 6,
}


class TestFilterFromYamlBandValidation:
    """Regression tests: invalid band parameters in the YAML must return 422, not 500."""

    def _write_and_post(self, client, tmp_path, band_dict):
        yaml_file = tmp_path / "bands.yaml"
        yaml_file.write_text(_yaml.safe_dump({"filter_bands": [band_dict]}))
        payload = dict(_BASE_YAML_PAYLOAD)
        payload["yaml_path"] = str(yaml_file)
        return client.post("/filter/from-yaml", json=payload)

    def test_negative_frequency_returns_422(self, client, tmp_path):
        resp = self._write_and_post(client, tmp_path,
            {"type": "lowpass", "frequency": -500, "q": 0.7, "order": 2, "enabled": True})
        assert resp.status_code == 422
        assert "frequency" in resp.json()["detail"]

    def test_zero_frequency_returns_422(self, client, tmp_path):
        resp = self._write_and_post(client, tmp_path,
            {"type": "lowpass", "frequency": 0, "q": 0.7, "order": 2, "enabled": True})
        assert resp.status_code == 422
        assert "frequency" in resp.json()["detail"]

    def test_q_zero_returns_422(self, client, tmp_path):
        resp = self._write_and_post(client, tmp_path,
            {"type": "peaking_eq", "frequency": 1000, "q": 0, "gain_db": 3, "order": 2, "enabled": True})
        assert resp.status_code == 422
        assert "q" in resp.json()["detail"]

    def test_q_negative_returns_422(self, client, tmp_path):
        resp = self._write_and_post(client, tmp_path,
            {"type": "peaking_eq", "frequency": 1000, "q": -1.5, "gain_db": 3, "order": 2, "enabled": True})
        assert resp.status_code == 422
        assert "q" in resp.json()["detail"]

    def test_order_zero_returns_422(self, client, tmp_path):
        resp = self._write_and_post(client, tmp_path,
            {"type": "lowpass", "frequency": 1000, "q": 0.7, "order": 0, "enabled": True})
        assert resp.status_code == 422
        assert "order" in resp.json()["detail"]

    def test_order_exceeds_max_returns_422(self, client, tmp_path):
        resp = self._write_and_post(client, tmp_path,
            {"type": "lowpass", "frequency": 1000, "q": 0.7, "order": 5, "enabled": True})
        assert resp.status_code == 422
        assert "order" in resp.json()["detail"]

    def test_unknown_filter_type_returns_422(self, client, tmp_path):
        resp = self._write_and_post(client, tmp_path,
            {"type": "BOGUS_TYPE", "frequency": 1000, "q": 0.7, "order": 2, "enabled": True})
        assert resp.status_code == 422
        assert "type" in resp.json()["detail"]

    def test_valid_band_still_returns_200(self, client, tmp_path):
        yaml_file = tmp_path / "valid.yaml"
        yaml_file.write_text(_yaml.safe_dump({"filter_bands": [
            {"type": "lowpass", "frequency": 4000, "q": 0.7, "order": 2, "enabled": True}
        ]}))
        payload = dict(_BASE_YAML_PAYLOAD)
        payload["yaml_path"] = str(yaml_file)
        resp = client.post("/filter/from-yaml", json=payload)
        assert resp.status_code == 200


