"""Regression tests for GET /fs/read — auto-resolution of geometry_path in project YAML.

Covers:
  - Project YAML with geometry_path → auto-resolves to geometry YAML
  - Raw geometry YAML (no geometry_path) → returns content as-is
  - File not found → 404
  - Path outside GDB_ROOT → 403
"""

import sys
import pytest
from pathlib import Path

# Ensure pyhorn_ui is importable (same pattern as test_api_filter.py)
_PYHORN_ROOT = Path(__file__).resolve().parent.parent.parent  # = /Users/guillaume/pyhorn
sys.path.insert(0, str(_GDB1))
sys.path.insert(0, str(_GDB1 / "pyhorn_ui"))

from fastapi.testclient import TestClient
from pyhorn_ui.server import app


@pytest.fixture
def client():
    return TestClient(app)


class TestFsRead:
    """Tests for GET /fs/read."""

    # ── Happy path ───────────────────────────────────────────────────────────

    def test_project_yaml_auto_resolves_geometry(self, client):
        """
        A project YAML with geometry_path should return the referenced
        geometry YAML content instead of the project YAML itself.
        """
        # projects/hiro.yaml has: geometry_path: ../source/hiro.yaml
        resp = client.get("/fs/read?path=/Users/guillaume/pyhorn/projects/hiro.yaml")
        assert resp.status_code == 200, resp.text
        data = resp.json()

        # Must indicate it resolved to a different file
        assert data["is_project_yaml"] is True
        assert "geometry_path" in data

        # The geometry_path should point to the source file
        geo_path = data["geometry_path"]
        assert "source/hiro.yaml" in geo_path

        # The content should be the geometry YAML (starts with enclosure_type)
        assert "enclosure_type:" in data["content"]
        # It should NOT contain the project-level fields from hiro.yaml
        assert "geometry_path:" not in data["content"]

    def test_raw_geometry_yaml_returns_as_is(self, client):
        """
        A raw geometry YAML (no geometry_path key) should be returned verbatim.
        """
        resp = client.get("/fs/read?path=/Users/guillaume/pyhorn/source/hiro.yaml")
        assert resp.status_code == 200, resp.text
        data = resp.json()

        # No auto-resolution markers
        assert data.get("is_project_yaml") is not True
        assert "geometry_path" not in data

        # Content is the raw geometry YAML
        assert "enclosure_type:" in data["content"]
        assert "coordinates:" in data["content"]

    def test_response_includes_original_path(self, client):
        """The response should echo back the requested path."""
        resp = client.get("/fs/read?path=/Users/guillaume/pyhorn/source/hiro.yaml")
        assert resp.status_code == 200
        data = resp.json()
        assert "path" in data
        assert "hiro.yaml" in data["path"]

    # ── Error cases ────────────────────────────────────────────────────────

    def test_file_not_found_404(self, client):
        """Requesting a non-existent file returns 404."""
        resp = client.get(
            "/fs/read?path=/Users/guillaume/pyhorn/this_file_does_not_exist_12345.yaml"
        )
        assert resp.status_code == 404

    def test_path_outside_gdb_root_403(self, client):
        """A path outside GDB_ROOT returns 403 Forbidden."""
        resp = client.get("/fs/read?path=/etc/passwd")
        assert resp.status_code == 403

    def test_path_traversal_blocked_403(self, client):
        """Path traversal attempts are blocked with 403."""
        resp = client.get("/fs/read?path=/Users/guillaume/pyhorn/../etc/passwd")
        assert resp.status_code == 403
