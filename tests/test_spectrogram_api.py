"""API tests for Spectrogram endpoints: /spectrogram/compute."""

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


# ── POST /spectrogram/compute ────────────────────────────────────────────────


class TestSpectrogramComputeSmoke:
    """Smoke tests for POST /spectrogram/compute — the STFT spectrogram engine."""

    @pytest.fixture
    def basic_spectrum(self):
        """A realistic horn SPL spectrum: 100 log-spaced frequencies, horn-like response."""
        import numpy as np

        freqs = np.logspace(np.log10(100), np.log10(5000), 100).tolist()
        # Simulate a horn SPL with a resonance peak around 1 kHz
        spl_db = [80 + 10 * np.exp(-((np.log10(f) - np.log10(1000)) ** 2) / 0.1) for f in freqs]
        p_mag = [0.001 * (10 ** (s / 20)) for s in spl_db]  # Pa (ref 20 µPa)
        phase = [-0.5 * np.log10(f / 100) for f in freqs]
        p_real = [m * np.cos(p) for m, p in zip(p_mag, phase)]
        p_imag = [m * np.sin(p) for m, p in zip(p_mag, phase)]
        return {"frequencies": freqs, "pressure_real": p_real, "pressure_imag": p_imag}

    def test_returns_200(self, client, basic_spectrum):
        resp = client.post("/spectrogram/compute", json=basic_spectrum)
        assert resp.status_code == 200, resp.text

    def test_response_has_time_ms_frequencies_spectrogram_db(self, client, basic_spectrum):
        data = client.post("/spectrogram/compute", json=basic_spectrum).json()
        assert {"time_ms", "frequencies", "spectrogram_db"}.issubset(data.keys())

    def test_time_ms_is_non_empty_list(self, client, basic_spectrum):
        data = client.post("/spectrogram/compute", json=basic_spectrum).json()
        assert isinstance(data["time_ms"], list)
        assert len(data["time_ms"]) > 0

    def test_frequencies_are_non_empty_and_finite(self, client, basic_spectrum):
        data = client.post("/spectrogram/compute", json=basic_spectrum).json()
        assert len(data["frequencies"]) > 0
        for f in data["frequencies"]:
            assert 0 <= f <= 25000, f"Frequency out of plausible range: {f}"

    def test_spectrogram_db_is_2d_list(self, client, basic_spectrum):
        data = client.post("/spectrogram/compute", json=basic_spectrum).json()
        assert isinstance(data["spectrogram_db"], list)
        assert len(data["spectrogram_db"]) > 0  # at least one time window
        assert isinstance(data["spectrogram_db"][0], list)  # rows = time windows
        assert len(data["spectrogram_db"][0]) > 0  # cols = freq bins

    def test_spectrogram_values_are_finite(self, client, basic_spectrum):
        data = client.post("/spectrogram/compute", json=basic_spectrum).json()
        for row in data["spectrogram_db"]:
            for val in row:
                assert float("-inf") < val < float("inf"), f"Non-finite spectrogram value: {val}"

    def test_window_ms_affects_time_resolution(self, client):
        """Smaller window_ms → more time windows (finer time resolution)."""
        import numpy as np

        # 200 freq points gives enough temporal resolution for the test
        freqs = np.logspace(np.log10(50), np.log10(8000), 200).tolist()
        spl_db = [80 + 10 * np.exp(-((np.log10(f) - np.log10(1000)) ** 2) / 0.1) for f in freqs]
        p_mag = [0.001 * (10 ** (s / 20)) for s in spl_db]
        phase = [-0.5 * np.log10(f / 100) for f in freqs]
        p_real = [m * np.cos(p) for m, p in zip(p_mag, phase)]
        p_imag = [m * np.sin(p) for m, p in zip(p_mag, phase)]

        small_window = {"frequencies": freqs, "pressure_real": p_real, "pressure_imag": p_imag, "window_ms": 2.0}
        large_window = {"frequencies": freqs, "pressure_real": p_real, "pressure_imag": p_imag, "window_ms": 50.0}

        data_small = client.post("/spectrogram/compute", json=small_window).json()
        data_large = client.post("/spectrogram/compute", json=large_window).json()

        # Smaller window = more windows for the same signal duration
        assert len(data_small["time_ms"]) > len(data_large["time_ms"])


class TestSpectrogramComputeErrors:
    """Error-case tests for POST /spectrogram/compute."""

    @pytest.fixture
    def basic_spectrum(self):
        """A realistic horn SPL spectrum: 100 log-spaced frequencies, horn-like response."""
        import numpy as np

        freqs = np.logspace(np.log10(100), np.log10(5000), 100).tolist()
        spl_db = [80 + 10 * np.exp(-((np.log10(f) - np.log10(1000)) ** 2) / 0.1) for f in freqs]
        p_mag = [0.001 * (10 ** (s / 20)) for s in spl_db]
        phase = [-0.5 * np.log10(f / 100) for f in freqs]
        p_real = [m * np.cos(p) for m, p in zip(p_mag, phase)]
        p_imag = [m * np.sin(p) for m, p in zip(p_mag, phase)]
        return {"frequencies": freqs, "pressure_real": p_real, "pressure_imag": p_imag}

    def test_overlap_must_be_in_0_to_1(self, client, basic_spectrum):
        """overlap >= 1 should return 422."""
        payload = {**basic_spectrum, "overlap": 1.0}
        resp = client.post("/spectrogram/compute", json=payload)
        assert resp.status_code == 422

    def test_overlap_negative_rejected(self, client, basic_spectrum):
        payload = {**basic_spectrum, "overlap": -0.1}
        resp = client.post("/spectrogram/compute", json=payload)
        assert resp.status_code == 422

    def test_too_few_frequencies_returns_422(self, client):
        payload = {
            "frequencies": [100.0],
            "pressure_real": [1.0],
            "pressure_imag": [0.0],
        }
        resp = client.post("/spectrogram/compute", json=payload)
        assert resp.status_code == 422

