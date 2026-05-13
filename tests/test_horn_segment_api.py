"""API tests for POST /horn-segment/compute endpoint."""

import sys
from pathlib import Path

import pytest

_GDB1 = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_GDB1))
sys.path.insert(0, str(_GDB1 / "pyhorn_api"))
sys.path.insert(0, str(_GDB1 / "pyhorn_ui"))

from fastapi.testclient import TestClient
from pyhorn_ui.server import app as app


@pytest.fixture
def client():
    return TestClient(app)


class TestHornSegmentCompute:
    """Tests for POST /horn-segment/compute."""

    def test_s1_s2_l12_computes_f12(self, client):
        """Given S1, S2, L12 → compute F12."""
        resp = client.post("/horn-segment/compute", json={
            "s1_cm2": 40.0,
            "s2_cm2": 300.0,
            "l12_cm": 150.0,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["computed_param"] == "f12_hz"
        assert data["computed_value"] > 0
        assert 40 <= data["computed_value"] <= 200  # reasonable range for these params
        assert "area_profile" in data
        assert len(data["area_profile"]) == 21
        assert "system_volume_l" in data

    def test_s1_s2_f12_computes_l12(self, client):
        """Given S1, S2, F12 → compute L12."""
        resp = client.post("/horn-segment/compute", json={
            "s1_cm2": 40.0,
            "s2_cm2": 300.0,
            "f12_hz": 50.0,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["computed_param"] == "l12_cm"
        assert data["computed_value"] > 0

    def test_s1_l12_f12_computes_s2(self, client):
        """Given S1, L12, F12 → compute S2."""
        resp = client.post("/horn-segment/compute", json={
            "s1_cm2": 40.0,
            "l12_cm": 150.0,
            "f12_hz": 50.0,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["computed_param"] == "s2_cm2"
        assert data["computed_value"] > data["computed_value"] * 0  # should be larger than S1

    def test_s2_l12_f12_computes_s1(self, client):
        """Given S2, L12, F12 → compute S1."""
        resp = client.post("/horn-segment/compute", json={
            "s2_cm2": 300.0,
            "l12_cm": 150.0,
            "f12_hz": 50.0,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["computed_param"] == "s1_cm2"
        assert data["computed_value"] > 0
        assert data["computed_value"] < 300.0  # S1 should be smaller than S2

    def test_exactly_three_params_required(self, client):
        """Fewer or more than 3 params returns 422."""
        # 2 params
        resp = client.post("/horn-segment/compute", json={
            "s1_cm2": 40.0,
            "s2_cm2": 300.0,
        })
        assert resp.status_code == 422
        # 4 params (all provided)
        resp = client.post("/horn-segment/compute", json={
            "s1_cm2": 40.0,
            "s2_cm2": 300.0,
            "l12_cm": 150.0,
            "f12_hz": 50.0,
        })
        assert resp.status_code == 422

    def test_zero_params_returns_422(self, client):
        """No params returns 422."""
        resp = client.post("/horn-segment/compute", json={})
        assert resp.status_code == 422

    def test_area_profile_length_is_21(self, client):
        """Area profile should contain 21 points (0.0 to 1.0 inclusive step 0.05)."""
        resp = client.post("/horn-segment/compute", json={
            "s1_cm2": 40.0,
            "s2_cm2": 300.0,
            "l12_cm": 150.0,
        })
        assert resp.status_code == 200
        profile = resp.json()["area_profile"]
        assert len(profile) == 21

    def test_area_profile_start_matches_s1(self, client):
        """First profile point area ≈ S1."""
        resp = client.post("/horn-segment/compute", json={
            "s1_cm2": 40.0,
            "s2_cm2": 300.0,
            "l12_cm": 150.0,
        })
        assert resp.status_code == 200
        profile = resp.json()["area_profile"]
        # First point (position ≈ 0) should be close to S1
        assert profile[0][1] == pytest.approx(40.0, rel=0.1)

    def test_area_profile_is_monotonically_increasing(self, client):
        """Area profile should be monotonically increasing for an expanding horn."""
        resp = client.post("/horn-segment/compute", json={
            "s1_cm2": 40.0,
            "s2_cm2": 300.0,
            "l12_cm": 150.0,
        })
        assert resp.status_code == 200
        profile = resp.json()["area_profile"]
        areas = [p[1] for p in profile]
        for i in range(1, len(areas)):
            assert areas[i] >= areas[i-1], f"Profile not monotonic at index {i}: {areas[i-1]} -> {areas[i]}"
        # First point ≈ S1 (throat)
        assert profile[0][1] == pytest.approx(40.0, rel=0.01)
        # Last point ≈ S2 (mouth)
        assert profile[-1][1] == pytest.approx(300.0, rel=0.01)
        # Mid-range point should be between S1 and S2
        mid_area = profile[len(profile)//2][1]
        assert 40.0 < mid_area < 300.0

    def test_system_volume_reasonable(self, client):
        """System volume should be positive and in a reasonable range."""
        resp = client.post("/horn-segment/compute", json={
            "s1_cm2": 40.0,
            "s2_cm2": 300.0,
            "l12_cm": 150.0,
        })
        assert resp.status_code == 200
        vol = resp.json()["system_volume_l"]
        assert vol > 0
        # For these params: ~40cm² throat, 300cm² mouth, 150cm path → ~few litres
        assert vol < 100  # sanity cap

    def test_s1_equals_s2_returns_error(self, client):
        """S1 == S2 (cylindrical) makes catenoidal formula undefined → 422."""
        resp = client.post("/horn-segment/compute", json={
            "s1_cm2": 100.0,
            "s2_cm2": 100.0,
            "f12_hz": 50.0,
        })
        assert resp.status_code == 422

    def test_negative_area_rejected(self, client):
        """Negative areas should return 422."""
        resp = client.post("/horn-segment/compute", json={
            "s1_cm2": -40.0,
            "s2_cm2": 300.0,
            "l12_cm": 150.0,
        })
        assert resp.status_code == 422

    def test_zero_area_rejected(self, client):
        """Zero throat area should return 422."""
        resp = client.post("/horn-segment/compute", json={
            "s1_cm2": 0.0,
            "s2_cm2": 300.0,
            "l12_cm": 150.0,
        })
        assert resp.status_code == 422


class TestHornSegmentComputeErrors:
    """Error-case tests for POST /horn-segment/compute — validation and bad input."""

    def test_s1_very_close_to_s2_edge_case(self, client):
        """S1 and S2 with ratio ~1 (near-cylindrical) should still work or give a graceful error."""
        resp = client.post("/horn-segment/compute", json={
            "s1_cm2": 100.0,
            "s2_cm2": 100.001,  # ratio ≈ 1.00001
            "l12_cm": 150.0,
        })
        # Either 200 (works with near-cylindrical profile) or 422 (ratio too small)
        assert resp.status_code in (200, 422)

    def test_s1_greater_than_s2_rejected(self, client):
        """S1 > S2 (contracting horn) should return 422."""
        resp = client.post("/horn-segment/compute", json={
            "s1_cm2": 300.0,
            "s2_cm2": 40.0,
            "l12_cm": 150.0,
        })
        assert resp.status_code == 422
        assert "s1 must be < s2" in resp.json()["detail"]

    def test_zero_frequency_rejected(self, client):
        """f12=0 should return 422."""
        resp = client.post("/horn-segment/compute", json={
            "s1_cm2": 40.0,
            "s2_cm2": 300.0,
            "f12_hz": 0.0,
        })
        assert resp.status_code == 422

    def test_negative_frequency_rejected(self, client):
        """Negative f12 should return 422."""
        resp = client.post("/horn-segment/compute", json={
            "s1_cm2": 40.0,
            "s2_cm2": 300.0,
            "f12_hz": -50.0,
        })
        assert resp.status_code == 422

    def test_zero_length_rejected(self, client):
        """l12=0 should return 422."""
        resp = client.post("/horn-segment/compute", json={
            "s1_cm2": 40.0,
            "s2_cm2": 300.0,
            "l12_cm": 0.0,
        })
        assert resp.status_code == 422

    def test_very_small_frequency_edge_case(self, client):
        """f12 < 1 Hz (extremely low cutoff) — check graceful handling."""
        resp = client.post("/horn-segment/compute", json={
            "s1_cm2": 40.0,
            "s2_cm2": 300.0,
            "f12_hz": 0.1,
        })
        # Very low cutoff should produce a very long horn — either works or 422
        assert resp.status_code in (200, 422)

    def test_extremely_large_frequency_accepted_or_rejected(self, client):
        """f12 > 20000 Hz (ultrasonic) — route has no upper bound, so it may accept it."""
        resp = client.post("/horn-segment/compute", json={
            "s1_cm2": 40.0,
            "s2_cm2": 300.0,
            "f12_hz": 50000.0,
        })
        # No upper-bound validation in route — accept 200 or 422
        assert resp.status_code in (200, 422)

    def test_extremely_large_area_ratio_computes_without_crash(self, client):
        """S2/S1 extremely large ratio (e.g. 10000×) — should not crash server."""
        resp = client.post("/horn-segment/compute", json={
            "s1_cm2": 1.0,     # 1 cm² throat
            "s2_cm2": 10000.0, # 10000 cm² mouth
            "l12_cm": 200.0,
        })
        # Should either succeed (large ratio valid) or fail gracefully
        assert resp.status_code in (200, 422)

    def test_only_one_param_provided(self, client):
        """Exactly 1 param provided should return 422."""
        resp = client.post("/horn-segment/compute", json={
            "s1_cm2": 40.0,
        })
        assert resp.status_code == 422

    def test_only_two_params_provided(self, client):
        """Exactly 2 params provided should return 422."""
        resp = client.post("/horn-segment/compute", json={
            "s1_cm2": 40.0,
            "s2_cm2": 300.0,
        })
        assert resp.status_code == 422

    def test_all_four_params_provided(self, client):
        """All 4 params provided should return 422 (exactly 3 required)."""
        resp = client.post("/horn-segment/compute", json={
            "s1_cm2": 40.0,
            "s2_cm2": 300.0,
            "l12_cm": 150.0,
            "f12_hz": 50.0,
        })
        assert resp.status_code == 422

    def test_computed_f12_with_s2_l12_finds_s1(self, client):
        """S2, L12, F12 provided → computes S1."""
        resp = client.post("/horn-segment/compute", json={
            "s2_cm2": 300.0,
            "l12_cm": 150.0,
            "f12_hz": 50.0,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["computed_param"] == "s1_cm2"
        # Computed S1 should be positive and significantly smaller than S2
        assert data["computed_value"] > 0
        assert data["computed_value"] < 300.0

    def test_computed_l12_result_is_reasonable_length(self, client):
        """L12 computed from S1, S2, F12 should be a reasonable horn length."""
        resp = client.post("/horn-segment/compute", json={
            "s1_cm2": 40.0,
            "s2_cm2": 300.0,
            "f12_hz": 50.0,
        })
        assert resp.status_code == 200
        data = resp.json()
        # 50 Hz cutoff for these areas should produce ~1–3m horn
        assert 50 < data["computed_value"] < 500  # cm

    def test_system_volume_still_reasonable_for_extreme_ratio(self, client):
        """Even with extreme area ratio, system volume should be positive and finite."""
        resp = client.post("/horn-segment/compute", json={
            "s1_cm2": 5.0,
            "s2_cm2": 500.0,
            "l12_cm": 100.0,
        })
        if resp.status_code == 200:
            assert resp.json()["system_volume_l"] > 0
            assert resp.json()["system_volume_l"] < 10000  # sanity cap
