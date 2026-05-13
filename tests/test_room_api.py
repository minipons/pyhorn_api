"""Smoke tests for POST /room-gain/compute endpoint."""

import sys
from pathlib import Path

_GDB1 = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_GDB1))
sys.path.insert(0, str(_GDB1 / "pyhorn_ui"))

import pytest
from fastapi.testclient import TestClient
from pyhorn_ui.server import app


@pytest.fixture
def client():
    return TestClient(app)


class TestRoomGainCompute:
    """Smoke tests for POST /room-gain/compute."""

    def test_room_gain_returns_200(self, client):
        """Endpoint should return 200 for valid request."""
        resp = client.post("/room-gain/compute", json={
            "frequencies": [20.0, 100.0, 500.0, 2000.0, 10000.0],
            "room_type": "free_space",
        })
        assert resp.status_code == 200

    def test_room_gain_response_schema(self, client):
        """Response should contain all required fields."""
        resp = client.post("/room-gain/compute", json={
            "frequencies": [20.0, 100.0, 1000.0],
            "room_type": "half_space",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert "frequencies" in data
        assert "room_gain_db" in data
        assert "room_type" in data
        assert "peak_gain_db" in data
        assert "model_note" in data
        assert "cutoff_frequency_hz" in data or "cutoff_frequency_hz" in data  # may be null

    def test_room_gain_free_space_zero_gain(self, client):
        """free_space should return 0 dB gain across all frequencies."""
        resp = client.post("/room-gain/compute", json={
            "frequencies": [20.0, 100.0, 500.0],
            "room_type": "free_space",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["room_type"] == "free_space"
        assert data["peak_gain_db"] == 0.0
        # All values should be exactly 0 for free_space
        for g in data["room_gain_db"]:
            assert g == 0.0

    def test_room_gain_half_space_positive_gain(self, client):
        """half_space should return positive peak gain (~3 dB)."""
        resp = client.post("/room-gain/compute", json={
            "frequencies": [20.0, 100.0, 500.0],
            "room_type": "half_space",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["room_type"] == "half_space"
        assert data["peak_gain_db"] > 0.0

    def test_room_gain_quarter_space_gain(self, client):
        """quarter_space should return ~6 dB peak gain."""
        resp = client.post("/room-gain/compute", json={
            "frequencies": [20.0, 100.0, 500.0],
            "room_type": "quarter_space",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["room_type"] == "quarter_space"
        assert data["peak_gain_db"] > 3.0  # ~6 dB

    def test_room_gain_eighth_space_highest_gain(self, client):
        """eighth_space should return the highest gain (+9 dB)."""
        resp = client.post("/room-gain/compute", json={
            "frequencies": [20.0, 100.0, 500.0],
            "room_type": "eighth_space",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["room_type"] == "eighth_space"
        assert data["peak_gain_db"] > 6.0  # ~9 dB

    def test_room_gain_with_distance_to_wall(self, client):
        """distance_to_wall_m parameter should set cutoff_frequency_hz in response."""
        resp = client.post("/room-gain/compute", json={
            "frequencies": [20.0, 100.0, 500.0],
            "room_type": "half_space",
            "distance_to_wall_m": 0.5,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["cutoff_frequency_hz"] is not None
        # cutoff = 343 / (2π * 0.5) ≈ 109 Hz
        assert 100.0 < data["cutoff_frequency_hz"] < 120.0

    def test_room_gain_frequencies_preserved(self, client):
        """Response should echo back the input frequencies unchanged."""
        freqs = [50.0, 200.0, 800.0, 3200.0]
        resp = client.post("/room-gain/compute", json={
            "frequencies": freqs,
            "room_type": "free_space",
        })
        assert resp.status_code == 200
        assert resp.json()["frequencies"] == freqs

    def test_room_gain_room_gain_db_length_matches_frequencies(self, client):
        """room_gain_db array should have same length as frequencies."""
        freqs = [20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 5000.0]
        resp = client.post("/room-gain/compute", json={
            "frequencies": freqs,
            "room_type": "half_space",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["room_gain_db"]) == len(freqs)

    def test_room_gain_invalid_room_type_error(self, client):
        """Invalid room_type should return an error response (422 or 500)."""
        resp = client.post("/room-gain/compute", json={
            "frequencies": [20.0, 100.0],
            "room_type": "invalid_type",
        })
        # Either Pydantic validation (422) or compute_room_gain ValueError (500)
        assert resp.status_code in (422, 500)

    def test_room_gain_missing_frequencies_422(self, client):
        """Missing frequencies field should return 422."""
        resp = client.post("/room-gain/compute", json={
            "room_type": "free_space",
        })
        assert resp.status_code == 422

    def test_room_gain_single_frequency_422(self, client):
        """At least 2 frequency points are required."""
        resp = client.post("/room-gain/compute", json={
            "frequencies": [100.0],
            "room_type": "free_space",
        })
        assert resp.status_code == 422
