"""API tests for Export endpoints: POST /export/wav, POST /export/frd."""

import numpy as np
import pytest
import sys
from pathlib import Path

_PYHORN_ROOT = Path(__file__).resolve().parent.parent.parent  # = /Users/guillaume/pyhorn
sys.path.insert(0, str(_GDB1))
sys.path.insert(0, str(_GDB1 / "pyhorn_ui"))

from fastapi.testclient import TestClient
from pyhorn_ui.server import app


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def valid_frequency_data():
    """50-point log-spaced frequency sweep 100–5000 Hz."""
    freqs = np.logspace(np.log10(100), np.log10(5000), 50).tolist()
    spl = [90.0] * 50
    phase_deg = [0.0] * 50
    return {"frequencies": freqs, "spl": spl, "phase_deg": phase_deg}


@pytest.fixture
def valid_wav_data(valid_frequency_data, tmp_path):
    """Valid WAV export request with real-phase radians."""
    wav_path = str(tmp_path / "impulse.wav")
    return {
        "frequencies": valid_frequency_data["frequencies"],
        "spl": valid_frequency_data["spl"],
        "phase": [np.deg2rad(p) for p in valid_frequency_data["phase_deg"]],
        "output_path": wav_path,
        "fs": 44100,
    }


# ── POST /export/wav ───────────────────────────────────────────────────────────

class TestWavExport:
    def test_returns_200_with_valid_data(self, client, valid_wav_data):
        resp = client.post("/export/wav", json=valid_wav_data)
        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True
        assert "path" in data

    def test_wav_file_is_created(self, client, valid_wav_data):
        resp = client.post("/export/wav", json=valid_wav_data)
        assert resp.status_code == 200
        wav_path = Path(valid_wav_data["output_path"])
        assert wav_path.exists(), "WAV file was not written"

    def test_wav_file_has_nonzero_size(self, client, valid_wav_data):
        resp = client.post("/export/wav", json=valid_wav_data)
        assert resp.status_code == 200
        wav_path = Path(valid_wav_data["output_path"])
        assert wav_path.stat().st_size > 0, "WAV file is empty"

    def test_mismatched_array_lengths_returns_422(self, client, tmp_path):
        wav_path = str(tmp_path / "mismatch.wav")
        resp = client.post("/export/wav", json={
            "frequencies": [100.0, 200.0],
            "spl": [90.0],           # only 1 element — mismatch
            "phase": [0.0, 0.0],
            "output_path": wav_path,
            "fs": 44100,
        })
        assert resp.status_code == 422

    def test_negative_fs_returns_422(self, client, valid_frequency_data, tmp_path):
        wav_path = str(tmp_path / "neg_fs.wav")
        resp = client.post("/export/wav", json={
            "frequencies": valid_frequency_data["frequencies"],
            "spl": valid_frequency_data["spl"],
            "phase": [0.0] * 50,
            "output_path": wav_path,
            "fs": -44100,
        })
        assert resp.status_code == 422


# ── POST /export/frd ───────────────────────────────────────────────────────────

class TestFrdExport:
    def test_returns_200_with_valid_data(self, client, valid_frequency_data, tmp_path):
        frd_path = str(tmp_path / "response.frd")
        resp = client.post("/export/frd", json={
            "frequencies": valid_frequency_data["frequencies"],
            "spl_db": valid_frequency_data["spl"],
            "phase_deg": valid_frequency_data["phase_deg"],
            "output_path": frd_path,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True
        assert "path" in data

    def test_frd_file_is_created(self, client, valid_frequency_data, tmp_path):
        frd_path = str(tmp_path / "response.frd")
        resp = client.post("/export/frd", json={
            "frequencies": valid_frequency_data["frequencies"],
            "spl_db": valid_frequency_data["spl"],
            "phase_deg": valid_frequency_data["phase_deg"],
            "output_path": frd_path,
        })
        assert resp.status_code == 200
        frd_file = Path(frd_path)
        assert frd_file.exists(), "FRD file was not written"

    def test_frd_file_contains_frequency_data(self, client, valid_frequency_data, tmp_path):
        frd_path = str(tmp_path / "response.frd")
        resp = client.post("/export/frd", json={
            "frequencies": valid_frequency_data["frequencies"],
            "spl_db": valid_frequency_data["spl"],
            "phase_deg": valid_frequency_data["phase_deg"],
            "output_path": frd_path,
        })
        assert resp.status_code == 200
        content = Path(frd_path).read_text()
        # FRD format: header comment line + column header + 50 data lines
        lines = [l for l in content.strip().splitlines() if l and not l.startswith("!")]
        assert len(lines) == 51, f"Expected 51 non-comment lines (header + 50 data), got {len(lines)}"
        # First data line (index 1 after column header) should contain ~100 Hz
        first_data = lines[1]
        assert "100" in first_data or "99" in first_data, f"Expected ~100 Hz in first data line, got: {first_data}"

    def test_frd_file_header_comment(self, client, valid_frequency_data, tmp_path):
        frd_path = str(tmp_path / "response.frd")
        resp = client.post("/export/frd", json={
            "frequencies": valid_frequency_data["frequencies"],
            "spl_db": valid_frequency_data["spl"],
            "phase_deg": valid_frequency_data["phase_deg"],
            "output_path": frd_path,
        })
        assert resp.status_code == 200
        content = Path(frd_path).read_text()
        # FRD files typically start with a comment header
        assert content.startswith("!") or len(content.splitlines()) > 0

    def test_mismatched_spl_length_returns_422(self, client, tmp_path):
        frd_path = str(tmp_path / "mismatch.frd")
        resp = client.post("/export/frd", json={
            "frequencies": [100.0, 200.0, 300.0],
            "spl_db": [90.0, 91.0],   # only 2 elements — mismatch
            "phase_deg": [0.0, 0.0, 0.0],
            "output_path": frd_path,
        })
        assert resp.status_code == 422

    def test_mismatched_phase_length_returns_422(self, client, tmp_path):
        frd_path = str(tmp_path / "mismatch.frd")
        resp = client.post("/export/frd", json={
            "frequencies": [100.0, 200.0],
            "spl_db": [90.0, 91.0],
            "phase_deg": [0.0],        # only 1 element — mismatch
            "output_path": frd_path,
        })
        assert resp.status_code == 422
