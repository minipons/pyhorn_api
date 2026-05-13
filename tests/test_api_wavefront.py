"""API tests for /wavefront/compute endpoint (pyhorn_api standalone)."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# Set up import paths to match how pyhorn_api is normally served
_PYHORN_ROOT = Path(__file__).resolve().parent.parent.parent  # = /Users/guillaume/pyhorn  (moved to pyhorn_api/tests)
sys.path.insert(0, str(_GDB1))
sys.path.insert(0, str(_GDB1 / "pyhorn_api"))

from fastapi.testclient import TestClient
from pyhorn_api.app import app
from pyhorn_core.solver.wavefront import WavefrontGrid


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def simple_polygon():
    """Minimal horn centreline polygon (closed rectangle, 4+ vertices for shapely)."""
    # boundary_condition_mask uses shapely.Polygon which needs at least 4 unique pts
    return [[0.0, 0.0], [1.0, 0.0], [1.0, 0.1], [0.0, 0.1]]


@pytest.fixture
def valid_request(simple_polygon):
    """Minimal well-formed request body."""
    return {
        "coordinates": simple_polygon,
        "frequency": 500.0,
        "nx": 40,
        "ny": 20,
        "wall_thickness": 0.005,
        "pml_width": 10,
    }


def _mock_grid(nx, ny, frequency, pressure_field=None):
    """Build a minimal WavefrontGrid with a configurable pressure field."""
    grid = MagicMock(spec=WavefrontGrid)
    grid.nx = nx
    grid.ny = ny
    grid.dx = 0.025
    grid.dy = 0.025
    grid.frequency = frequency
    grid.k = 2.0 * np.pi * frequency / 343.0
    if pressure_field is not None:
        grid.pressure_field = pressure_field
    else:
        grid.pressure_field = np.zeros((ny, nx), dtype=np.complex128)
    return grid


# ─── Shared patch helpers ──────────────────────────────────────────────────────

from contextlib import ExitStack

def _wavefront_patches(mock_grid):
    """Return an ExitStack that patches boundary_condition_mask and solve_2d_wave_pml."""
    wall_mask = np.zeros((mock_grid.ny, mock_grid.nx), dtype=bool)
    stack = ExitStack()
    stack.enter_context(patch("pyhorn_api.routes.wavefront.boundary_condition_mask", return_value=wall_mask))
    stack.enter_context(patch("pyhorn_api.routes.wavefront.solve_2d_wave_pml", return_value=mock_grid))
    return stack


# ─── Tests ─────────────────────────────────────────────────────────────────────

class TestWavefrontCompute:
    """Tests for POST /wavefront/compute."""

    def test_returns_200(self, client, valid_request):
        """Endpoint returns 200 on valid input."""
        mock = _mock_grid(40, 20, 500.0)
        with _wavefront_patches(mock), patch("pyhorn_api.routes.wavefront.ka_warning", return_value=None):
            resp = client.post("/wavefront/compute", json=valid_request)
        assert resp.status_code == 200

    def test_response_has_required_fields(self, client, valid_request):
        """Response contains every field specified in WavefrontComputeResponse."""
        mock = _mock_grid(40, 20, 500.0)
        with _wavefront_patches(mock), patch("pyhorn_api.routes.wavefront.ka_warning", return_value=None):
            resp = client.post("/wavefront/compute", json=valid_request)
        data = resp.json()
        for field in (
            "frequency_hz", "k_radm", "nx", "ny", "dx_m", "dy_m",
            "mesh_x", "mesh_y", "p_magnitude", "p_real",
            "horn_polygon_m", "source_x_m", "source_y_m", "ka_validity",
        ):
            assert field in data, f"Missing field: {field}"

    def test_pressure_field_shape_matches_grid(self, client):
        """p_magnitude and p_real are 2-D arrays with shape (ny, nx)."""
        nx, ny = 30, 15
        p_field = np.random.randn(ny, nx) + 1j * np.random.randn(ny, nx)
        mock = _mock_grid(nx, ny, 500.0, pressure_field=p_field)
        with _wavefront_patches(mock), patch("pyhorn_api.routes.wavefront.ka_warning", return_value=None):
            resp = client.post("/wavefront/compute", json={
                "coordinates": [[0.0, 0.0], [1.0, 0.0], [1.0, 0.1], [0.0, 0.1]],
                "frequency": 500.0,
                "nx": nx,
                "ny": ny,
            })
        data = resp.json()
        assert len(data["p_magnitude"]) == ny
        assert len(data["p_magnitude"][0]) == nx
        assert len(data["p_real"]) == ny
        assert len(data["p_real"][0]) == nx

    def test_ka_warning_fires_when_ka_above_threshold(self, client, simple_polygon):
        """When ka_warning returns a non-None string the ka_validity field reflects it."""
        warning_msg = (
            "[ka_warning] k·a = 0.73 ≥ 0.5 at 2000.0 Hz.\n"
            "  Transverse wave effects are significant — 1-D horn model "
            "accuracy is reduced."
        )
        mock = _mock_grid(40, 20, 2000.0)
        with _wavefront_patches(mock), patch("pyhorn_api.routes.wavefront.ka_warning", return_value=warning_msg):
            resp = client.post("/wavefront/compute", json={
                "coordinates": simple_polygon,
                "frequency": 2000.0,
                "nx": 40,
                "ny": 20,
            })
        assert resp.status_code == 200
        data = resp.json()
        assert "ka_warning" in data["ka_validity"].lower() or "k·a" in data["ka_validity"]

    def test_ka_validity_clear_when_below_threshold(self, client, simple_polygon):
        """When ka_warning returns None the ka_validity confirms k·a < 0.5."""
        mock = _mock_grid(40, 20, 200.0)
        with _wavefront_patches(mock), patch("pyhorn_api.routes.wavefront.ka_warning", return_value=None):
            resp = client.post("/wavefront/compute", json={
                "coordinates": simple_polygon,
                "frequency": 200.0,
                "nx": 40,
                "ny": 20,
            })
        assert resp.status_code == 200
        data = resp.json()
        assert "k·a < 0.5" in data["ka_validity"]

    def test_rejects_invalid_coordinates_not_2d(self, client, valid_request):
        """coordinates must be a list of [x, y] pairs — flat list raises 422."""
        invalid = valid_request.copy()
        invalid["coordinates"] = [0.0, 0.0, 1.0, 0.0]  # flat list, not pairs
        resp = client.post("/wavefront/compute", json=invalid)
        assert resp.status_code == 422

    def test_rejects_coordinates_wrong_inner_length(self, client, valid_request):
        """Each coordinate pair must have exactly 2 elements."""
        invalid = valid_request.copy()
        invalid["coordinates"] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]  # 3 elements each
        resp = client.post("/wavefront/compute", json=invalid)
        assert resp.status_code == 422

    def test_uses_default_source_when_not_provided(self, client, simple_polygon):
        """source_x/y are optional; endpoint defaults to polygon centroid."""
        mock = _mock_grid(40, 20, 500.0)
        with _wavefront_patches(mock), patch("pyhorn_api.routes.wavefront.ka_warning", return_value=None) as mock_ka:
            resp = client.post("/wavefront/compute", json={
                "coordinates": simple_polygon,
                "frequency": 500.0,
                "nx": 40,
                "ny": 20,
                # no source_x / source_y
            })
        assert resp.status_code == 200
        # solve_2d_wave_pml was called — centroid of [[0,0],[1,0],[1,0.1],[0,0.1]] is (0.5, 0.05)
        from pyhorn_core.solver.wavefront import solve_2d_wave_pml
        # The patch replaces it so we verify via the response instead
        data = resp.json()
        assert abs(data["source_x_m"] - 0.5) < 1e-6
        assert abs(data["source_y_m"] - 0.05) < 1e-6

    def test_explicit_source_overrides_default(self, client, simple_polygon):
        """Providing source_x/y uses those values instead of the centroid."""
        mock = _mock_grid(40, 20, 500.0)
        with _wavefront_patches(mock), patch("pyhorn_api.routes.wavefront.ka_warning", return_value=None):
            resp = client.post("/wavefront/compute", json={
                "coordinates": simple_polygon,
                "frequency": 500.0,
                "nx": 40,
                "ny": 20,
                "source_x": 0.1,
                "source_y": 0.05,
            })
        assert resp.status_code == 200
        data = resp.json()
        assert data["source_x_m"] == 0.1
        assert data["source_y_m"] == 0.05

    def test_horn_polygon_echoed_in_response(self, client, simple_polygon):
        """The horn polygon submitted in coordinates is returned verbatim."""
        mock = _mock_grid(40, 20, 500.0)
        with _wavefront_patches(mock), patch("pyhorn_api.routes.wavefront.ka_warning", return_value=None):
            resp = client.post("/wavefront/compute", json={
                "coordinates": simple_polygon,
                "frequency": 500.0,
                "nx": 40,
                "ny": 20,
            })
        data = resp.json()
        assert data["horn_polygon_m"] == simple_polygon

    def test_nx_ny_echoed_in_response(self, client, simple_polygon):
        """The requested grid dimensions are reflected in the response."""
        mock = _mock_grid(25, 12, 500.0)
        with _wavefront_patches(mock), patch("pyhorn_api.routes.wavefront.ka_warning", return_value=None):
            resp = client.post("/wavefront/compute", json={
                "coordinates": simple_polygon,
                "frequency": 500.0,
                "nx": 25,
                "ny": 12,
            })
        data = resp.json()
        assert data["nx"] == 25
        assert data["ny"] == 12

    def test_k_radm_is_wave_number(self, client, simple_polygon):
        """k_radm should be approximately 2πf / C."""
        from pyhorn_core.solver.models import C
        freq = 1000.0
        expected_k = 2.0 * np.pi * freq / C
        mock = _mock_grid(40, 20, freq)
        with _wavefront_patches(mock), patch("pyhorn_api.routes.wavefront.ka_warning", return_value=None):
            resp = client.post("/wavefront/compute", json={
                "coordinates": simple_polygon,
                "frequency": freq,
                "nx": 40,
                "ny": 20,
            })
        data = resp.json()
        assert abs(data["k_radm"] - expected_k) < 1e-6
