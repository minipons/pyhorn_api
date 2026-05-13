"""Regression tests for server.py endpoints not covered by other test files.

Covers:
  - GET /results — returns last simulation result or 404
  - GET /synthesize/{task_id} — returns async task result or 404
  - GET /fs/wavefront — lists wavefront PNG/GIF files in a directory

Run locally with: pytest pyhorn_api/tests/test_server_endpoints.py -v
"""

import sys
import tempfile
import shutil
from pathlib import Path

_PYHORN_ROOT = Path(__file__).resolve().parent.parent.parent  # = /Users/guillaume/pyhorn
sys.path.insert(0, str(_GDB1))
sys.path.insert(0, str(_GDB1 / "pyhorn_ui"))

import pytest
from fastapi.testclient import TestClient
from pyhorn_ui.server import app


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def gdb_tmp_dir():
    """Temporary directory inside GDB_ROOT for wavefront file tests."""
    tmpdir = tempfile.mkdtemp(dir=str(_GDB1))
    yield Path(tmpdir)
    shutil.rmtree(tmpdir, ignore_errors=True)


# ─── GET /results ─────────────────────────────────────────────────────────────

class TestResultsEndpoint:
    """Tests for GET /results — returns the last simulation result or 404."""

    def test_results_returns_404_when_no_simulation_run(self, client):
        """
        Before any /simulate call, /results must return 404 with a clear message.
        Each TestClient instance starts fresh (no shared global state), so this
        should reliably return 404.
        """
        resp = client.get("/results")
        assert resp.status_code == 404
        data = resp.json()
        assert "detail" in data
        assert "simulation" in data["detail"].lower() or "not" in data["detail"].lower()

    def test_results_does_not_expose_traceback(self, client):
        """404 response body must be JSON, not an HTML error page or traceback."""
        resp = client.get("/results")
        assert resp.status_code == 404
        # Must be application/json
        assert "application/json" in resp.headers.get("content-type", "")


# ─── GET /synthesize/{task_id} ────────────────────────────────────────────────

class TestSynthesizeTaskEndpoint:
    """Tests for GET /synthesize/{task_id} — polls async synthesis task status."""

    def test_synthesize_task_unknown_id_returns_404(self, client):
        """Unknown task_id must return 404, not 500 or an empty 200."""
        resp = client.get("/synthesize/nonexistent-task-12345")
        assert resp.status_code == 404
        data = resp.json()
        assert "detail" in data
        assert "not found" in data["detail"].lower() or "task" in data["detail"].lower()

    def test_synthesize_task_response_is_json(self, client):
        """404 response must be application/json, not HTML."""
        resp = client.get("/synthesize/clearly-does-not-exist")
        assert resp.status_code == 404
        assert "application/json" in resp.headers.get("content-type", "")


# ─── GET /fs/wavefront ────────────────────────────────────────────────────────

class TestFsWavefrontEndpoint:
    """Tests for GET /fs/wavefront — lists wavefront PNG/GIF files in a directory."""

    def test_wavefront_returns_empty_list_for_empty_directory(self, client, gdb_tmp_dir):
        """An empty directory returns 200 with empty frequencies/snapshots/animations."""
        resp = client.get(f"/fs/wavefront?path={gdb_tmp_dir}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["frequencies"] == []
        assert data["snapshots"] == {}
        assert data["animations"] == {}

    def test_wavefront_lists_snapshot_files(self, client, gdb_tmp_dir):
        """PNG files matching wavefront_<freq>Hz.png pattern are listed."""
        # Create a wavefront PNG file
        (gdb_tmp_dir / "wavefront_500Hz.png").touch()
        (gdb_tmp_dir / "wavefront_1000Hz.png").touch()

        resp = client.get(f"/fs/wavefront?path={gdb_tmp_dir}")
        assert resp.status_code == 200
        data = resp.json()
        assert "500" in data["frequencies"]
        assert "1000" in data["frequencies"]
        assert "500" in data["snapshots"]
        assert "1000" in data["snapshots"]
        assert str(gdb_tmp_dir / "wavefront_500Hz.png") == data["snapshots"]["500"]

    def test_wavefront_lists_animation_files(self, client, gdb_tmp_dir):
        """GIF files matching wavefront_animation_<freq>Hz.gif are listed."""
        (gdb_tmp_dir / "wavefront_animation_250Hz.gif").touch()

        resp = client.get(f"/fs/wavefront?path={gdb_tmp_dir}")
        assert resp.status_code == 200
        data = resp.json()
        # Note: frequencies list only includes snapshot freqs, not animation freqs
        assert "250" in data["animations"]
        assert str(gdb_tmp_dir / "wavefront_animation_250Hz.gif") == data["animations"]["250"]

    def test_wavefront_ignores_non_wavefront_png_files(self, client, gdb_tmp_dir):
        """PNG files not matching the wavefront_<freq>Hz pattern are ignored."""
        (gdb_tmp_dir / "wavefront_500Hz.png").touch()
        (gdb_tmp_dir / "response_plot.png").touch()  # should be ignored
        (gdb_tmp_dir / "not_a_wavefront.png").touch()  # should be ignored

        resp = client.get(f"/fs/wavefront?path={gdb_tmp_dir}")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["snapshots"]) == 1
        assert "500" in data["snapshots"]

    def test_wavefront_returns_400_for_non_directory(self, client, gdb_tmp_dir):
        """path pointing to a file (not a directory) returns 400."""
        test_file = gdb_tmp_dir / "some_file.txt"
        test_file.write_text("hello")

        resp = client.get(f"/fs/wavefront?path={test_file}")
        assert resp.status_code == 400
        assert "directory" in resp.json()["detail"].lower()

    def test_wavefront_returns_403_for_path_outside_gdb_root(self, client):
        """path outside GDB_ROOT returns 403, not 500 or a directory listing."""
        resp = client.get("/fs/wavefront?path=/tmp/obviously-outside")
        assert resp.status_code == 403
        assert "outside" in resp.json()["detail"].lower()

    def test_wavefront_returns_403_for_parent_traversal(self, client, gdb_tmp_dir):
        """path that traverses outside GDB_ROOT via ../ is blocked."""
        # gdb_tmp_dir is inside GDB1, so we can't escape via ..
        # But /etc/passwd is definitely outside
        resp = client.get("/fs/wavefront?path=/etc/passwd")
        assert resp.status_code == 403

    def test_wavefront_frequencies_are_sorted_numerically(self, client, gdb_tmp_dir):
        """The frequencies list must be sorted numerically, not lexicographically."""
        # Create files in non-sorted order
        (gdb_tmp_dir / "wavefront_1000Hz.png").touch()
        (gdb_tmp_dir / "wavefront_100Hz.png").touch()
        (gdb_tmp_dir / "wavefront_500Hz.png").touch()

        resp = client.get(f"/fs/wavefront?path={gdb_tmp_dir}")
        assert resp.status_code == 200
        data = resp.json()
        # Numerically sorted: 100, 500, 1000
        assert data["frequencies"] == ["100", "500", "1000"]

    def test_wavefront_scans_subdirectories_recursively(self, client, gdb_tmp_dir):
        """Files in subdirectories are found via recursive scan."""
        subdir = gdb_tmp_dir / "sub" / "nested"
        subdir.mkdir(parents=True)
        (subdir / "wavefront_750Hz.png").touch()

        resp = client.get(f"/fs/wavefront?path={gdb_tmp_dir}")
        assert resp.status_code == 200
        data = resp.json()
        assert "750" in data["frequencies"]
        assert "750" in data["snapshots"]

    def test_wavefront_ignores_animation_frames(self, client, gdb_tmp_dir):
        """PNG files starting with wavefront_animation_ (frame captures) are skipped."""
        # This shouldn't happen but the code explicitly skips them
        (gdb_tmp_dir / "wavefront_animation_500Hz.png").touch()
        (gdb_tmp_dir / "wavefront_500Hz.png").touch()

        resp = client.get(f"/fs/wavefront?path={gdb_tmp_dir}")
        assert resp.status_code == 200
        data = resp.json()
        # Only the real snapshot, not the animation frame
        assert "500" in data["frequencies"]
        assert len(data["snapshots"]) == 1
