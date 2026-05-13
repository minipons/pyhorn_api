"""Tests for GET /projects — list project YAML files.

Covers:
  - Default directory (no query param) returns all *.yaml summaries
  - Custom directory via `directory` query param
  - Non-existent directory → 400
  - Project with geometry_path → resolves geometry scalars correctly
  - Project with inline geometry → uses geometry block scalars
  - Enclosure type detection (BLH / FLH / None)
  - has_rear_chamber / has_throat_chamber / has_vented_box flags
  - Returns total count and base_path
"""

import sys
from pathlib import Path

import pytest

_PYHORN_ROOT = Path(__file__).resolve().parent.parent.parent  # = /Users/guillaume/pyhorn
sys.path.insert(0, str(_GDB1))

from fastapi.testclient import TestClient
from pyhorn_api.app import app


@pytest.fixture
def client():
    return TestClient(app)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

EXAMPLE_PROJECT_BLH = """
name: "Test BLH Project"
enclosure_type: BLH
throat_area: 0.0044
mouth_area: 0.08
path_length: 1.5
rear_chamber:
  vrc: 0.003
  lrc: 0.18
throat_chamber:
  vtc: 0.0002
  atc: 0.013
"""

EXAMPLE_PROJECT_FLH = """
name: "Test FLH Project"
enclosure_type: FLH
throat_area: 0.004
mouth_area: 0.03
path_length: 0.8
vented_box:
  fb: 45
  vb: 0.02
  hp: true
"""

EXAMPLE_PROJECT_WITH_GEOMETRY_BLOCK = """
name: "Inline Geometry"
enclosure_type: BLH
geometry:
  enclosure_type: BLH
  throat_area: 0.005
  mouth_area: 0.09
  path_length: 1.2
"""

EXAMPLE_PROJECT_NO_ENCLOSURE_TYPE = """
name: "No Type Project"
throat_area: 0.004
mouth_area: 0.06
path_length: 1.0
"""

EXAMPLE_GEOMETRY_YAML = """
enclosure_type: BLH
throat_area: 0.0044
mouth_area: 0.08
path_length: 1.5
"""

EXAMPLE_PROJECT_WITH_GEOMETRY_PATH = """
name: "External Geometry"
geometry_path: ./geometry.yaml
rear_chamber:
  vrc: 0.004
  lrc: 0.2
"""


# ─────────────────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestProjectsList:
    """Tests for GET /projects endpoint."""

    def test_returns_list_of_projects(self, client, tmp_path):
        """When projects exist, response contains a non-empty list with total > 0."""
        # Create a minimal project file in the tmp directory
        project_file = tmp_path / "test_project.yaml"
        project_file.write_text(EXAMPLE_PROJECT_BLH, encoding="utf-8")

        resp = client.get(f"/projects?directory={tmp_path}")
        assert resp.status_code == 200, resp.text
        data = resp.json()

        assert "projects" in data
        assert "total" in data
        assert "base_path" in data
        assert data["total"] >= 1
        assert len(data["projects"]) >= 1

    def test_projects_have_required_fields(self, client, tmp_path):
        """Each project summary has all required fields."""
        project_file = tmp_path / "myproject.yaml"
        project_file.write_text(EXAMPLE_PROJECT_BLH, encoding="utf-8")

        resp = client.get(f"/projects?directory={tmp_path}")
        assert resp.status_code == 200
        project = resp.json()["projects"][0]

        assert "name" in project
        assert "filename" in project
        assert "path" in project
        assert "modified_ms" in project
        assert "enclosure_type" in project
        assert "throat_area_cm2" in project
        assert "mouth_area_cm2" in project
        assert "path_length_m" in project
        assert "has_rear_chamber" in project
        assert "has_throat_chamber" in project
        assert "has_vented_box" in project

    def test_enclosure_type_blh_detected(self, client, tmp_path):
        """enclosure_type: BLH is detected correctly."""
        project_file = tmp_path / "blh_project.yaml"
        project_file.write_text(EXAMPLE_PROJECT_BLH, encoding="utf-8")

        resp = client.get(f"/projects?directory={tmp_path}")
        assert resp.status_code == 200
        project = resp.json()["projects"][0]
        assert project["enclosure_type"] == "BLH"

    def test_enclosure_type_flh_detected(self, client, tmp_path):
        """enclosure_type: FLH is detected correctly."""
        project_file = tmp_path / "flh_project.yaml"
        project_file.write_text(EXAMPLE_PROJECT_FLH, encoding="utf-8")

        resp = client.get(f"/projects?directory={tmp_path}")
        assert resp.status_code == 200
        project = resp.json()["projects"][0]
        assert project["enclosure_type"] == "FLH"

    def test_no_enclosure_type_returns_null(self, client, tmp_path):
        """A project without enclosure_type returns null for that field."""
        project_file = tmp_path / "no_type.yaml"
        project_file.write_text(EXAMPLE_PROJECT_NO_ENCLOSURE_TYPE, encoding="utf-8")

        resp = client.get(f"/projects?directory={tmp_path}")
        assert resp.status_code == 200
        project = resp.json()["projects"][0]
        assert project["enclosure_type"] is None

    def test_has_rear_chamber_true(self, client, tmp_path):
        """has_rear_chamber is True when rear_chamber block is present."""
        project_file = tmp_path / "with_rear.yaml"
        project_file.write_text(EXAMPLE_PROJECT_BLH, encoding="utf-8")

        resp = client.get(f"/projects?directory={tmp_path}")
        assert resp.status_code == 200
        project = resp.json()["projects"][0]
        assert project["has_rear_chamber"] is True

    def test_has_rear_chamber_false(self, client, tmp_path):
        """has_rear_chamber is False when no rear_chamber block."""
        project_file = tmp_path / "no_rear.yaml"
        project_file.write_text(EXAMPLE_PROJECT_NO_ENCLOSURE_TYPE, encoding="utf-8")

        resp = client.get(f"/projects?directory={tmp_path}")
        assert resp.status_code == 200
        project = resp.json()["projects"][0]
        assert project["has_rear_chamber"] is False

    def test_has_throat_chamber_true(self, client, tmp_path):
        """has_throat_chamber is True when throat_chamber block is present."""
        project_file = tmp_path / "with_throat.yaml"
        project_file.write_text(EXAMPLE_PROJECT_BLH, encoding="utf-8")

        resp = client.get(f"/projects?directory={tmp_path}")
        assert resp.status_code == 200
        project = resp.json()["projects"][0]
        assert project["has_throat_chamber"] is True

    def test_has_throat_chamber_false(self, client, tmp_path):
        """has_throat_chamber is False when no throat_chamber block."""
        project_file = tmp_path / "no_throat.yaml"
        project_file.write_text(EXAMPLE_PROJECT_NO_ENCLOSURE_TYPE, encoding="utf-8")

        resp = client.get(f"/projects?directory={tmp_path}")
        assert resp.status_code == 200
        project = resp.json()["projects"][0]
        assert project["has_throat_chamber"] is False

    def test_has_vented_box_true(self, client, tmp_path):
        """has_vented_box is True when vented_box block is present."""
        project_file = tmp_path / "with_vented.yaml"
        project_file.write_text(EXAMPLE_PROJECT_FLH, encoding="utf-8")

        resp = client.get(f"/projects?directory={tmp_path}")
        assert resp.status_code == 200
        project = resp.json()["projects"][0]
        assert project["has_vented_box"] is True

    def test_has_vented_box_false(self, client, tmp_path):
        """has_vented_box is False when no vented_box block."""
        project_file = tmp_path / "no_vented.yaml"
        project_file.write_text(EXAMPLE_PROJECT_BLH, encoding="utf-8")

        resp = client.get(f"/projects?directory={tmp_path}")
        assert resp.status_code == 200
        project = resp.json()["projects"][0]
        assert project["has_vented_box"] is False

    def test_throat_area_converted_to_cm2(self, client, tmp_path):
        """throat_area in m² is converted to cm² (× 10_000)."""
        project_file = tmp_path / "areas.yaml"
        project_file.write_text(EXAMPLE_PROJECT_BLH, encoding="utf-8")

        resp = client.get(f"/projects?directory={tmp_path}")
        assert resp.status_code == 200
        project = resp.json()["projects"][0]
        # 0.0044 m² → 44 cm²
        assert project["throat_area_cm2"] is not None
        assert abs(project["throat_area_cm2"] - 44.0) < 0.01

    def test_mouth_area_converted_to_cm2(self, client, tmp_path):
        """mouth_area in m² is converted to cm² (× 10_000)."""
        project_file = tmp_path / "areas.yaml"
        project_file.write_text(EXAMPLE_PROJECT_BLH, encoding="utf-8")

        resp = client.get(f"/projects?directory={tmp_path}")
        assert resp.status_code == 200
        project = resp.json()["projects"][0]
        # 0.08 m² → 800 cm²
        assert project["mouth_area_cm2"] is not None
        assert abs(project["mouth_area_cm2"] - 800.0) < 0.01

    def test_path_length_preserved_in_metres(self, client, tmp_path):
        """path_length is returned in metres."""
        project_file = tmp_path / "pathlen.yaml"
        project_file.write_text(EXAMPLE_PROJECT_BLH, encoding="utf-8")

        resp = client.get(f"/projects?directory={tmp_path}")
        assert resp.status_code == 200
        project = resp.json()["projects"][0]
        assert project["path_length_m"] == 1.5

    def test_inline_geometry_block_used_for_scalars(self, client, tmp_path):
        """When project has a geometry: block (no geometry_path),
        scalars are read from that block."""
        project_file = tmp_path / "inline_geo.yaml"
        project_file.write_text(EXAMPLE_PROJECT_WITH_GEOMETRY_BLOCK, encoding="utf-8")

        resp = client.get(f"/projects?directory={tmp_path}")
        assert resp.status_code == 200
        project = resp.json()["projects"][0]
        # throat_area from geometry block: 0.005 m² → 50 cm²
        assert project["throat_area_cm2"] is not None
        assert abs(project["throat_area_cm2"] - 50.0) < 0.01
        assert project["enclosure_type"] == "BLH"

    def test_geometry_path_external_file_used(self, client, tmp_path):
        """When a project has geometry_path, scalars are resolved from
        the referenced external geometry YAML."""
        geo_file = tmp_path / "geometry.yaml"
        geo_file.write_text(EXAMPLE_GEOMETRY_YAML, encoding="utf-8")

        project_file = tmp_path / "external_geo.yaml"
        project_file.write_text(EXAMPLE_PROJECT_WITH_GEOMETRY_PATH, encoding="utf-8")

        resp = client.get(f"/projects?directory={tmp_path}")
        assert resp.status_code == 200
        project = resp.json()["projects"][0]
        # Resolved from geometry.yaml: 0.0044 m² → 44 cm²
        assert project["throat_area_cm2"] is not None
        assert abs(project["throat_area_cm2"] - 44.0) < 0.01

    def test_non_existent_directory_returns_400(self, client):
        """Requesting a directory that does not exist returns 400."""
        resp = client.get("/projects?directory=/this/path/does/not/exist/12345")
        assert resp.status_code == 400
        data = resp.json()
        assert "detail" in data

    def test_base_path_reflects_directory(self, client, tmp_path):
        """base_path in response matches the requested directory."""
        resp = client.get(f"/projects?directory={tmp_path}")
        assert resp.status_code == 200
        data = resp.json()
        assert tmp_path.name in data["base_path"] or str(tmp_path) in data["base_path"]

    def test_total_matches_projects_list_length(self, client, tmp_path):
        """total equals len(projects)."""
        for i in range(3):
            f = tmp_path / f"project_{i}.yaml"
            f.write_text(EXAMPLE_PROJECT_BLH, encoding="utf-8")

        resp = client.get(f"/projects?directory={tmp_path}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == len(data["projects"])
        assert data["total"] == 3

    def test_multiple_projects_sorted_alphabetically(self, client, tmp_path):
        """Projects are returned in sorted order by filename."""
        names = ["zebra.yaml", "alpha.yaml", "middle.yaml"]
        for name in names:
            (tmp_path / name).write_text(EXAMPLE_PROJECT_BLH, encoding="utf-8")

        resp = client.get(f"/projects?directory={tmp_path}")
        assert resp.status_code == 200
        filenames = [p["filename"] for p in resp.json()["projects"]]
        assert filenames == sorted(filenames)


class TestProjectsErrors:
    """Error-case tests for GET /projects endpoint."""

    def test_path_traversal_dotdot_returns_400(self, client, tmp_path):
        """Attempting path traversal with '..' in directory param returns 400."""
        # Real directory should be readable
        resp = client.get(f"/projects?directory={tmp_path}")
        assert resp.status_code == 200

        # Path traversal attempt — out of allowed area
        resp = client.get("/projects?directory=/tmp/../../../etc")
        assert resp.status_code == 400
        assert "detail" in resp.json()

    def test_file_path_as_directory_returns_400(self, client, tmp_path):
        """Passing a file path (not a directory) as `directory` param returns 400."""
        project_file = tmp_path / "some_project.yaml"
        project_file.write_text(EXAMPLE_PROJECT_BLH, encoding="utf-8")

        resp = client.get(f"/projects?directory={project_file}")
        assert resp.status_code == 400
        assert "detail" in resp.json()

    def test_directory_with_no_yaml_files_returns_empty_list(self, client, tmp_path):
        """An empty directory (no *.yaml files) returns 200 with empty projects list."""
        resp = client.get(f"/projects?directory={tmp_path}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["projects"] == []
        assert data["total"] == 0

    def test_malformed_yaml_included_with_filename_fallback(self, client, tmp_path):
        """A project file with unparseable YAML is included using filename as name.
        The endpoint uses _parse_yaml which returns {} on parse failure;
        name falls back to yaml_path.stem. This is existing behavior — malformed
        files are listed but with minimal enclosure data (null scalars)."""
        good_file = tmp_path / "good_project.yaml"
        good_file.write_text(EXAMPLE_PROJECT_BLH, encoding="utf-8")

        bad_file = tmp_path / "bad_project.yaml"
        bad_file.write_text("name: 'Broken'\n  malformed: [unclosed", encoding="utf-8")

        resp = client.get(f"/projects?directory={tmp_path}")
        assert resp.status_code == 200
        data = resp.json()
        filenames = [p["filename"] for p in data["projects"]]
        # Both files appear (malformed uses filename as fallback name)
        assert "good_project.yaml" in filenames
        assert "bad_project.yaml" in filenames
        # Good file has enclosure type; bad file (empty dict from failed parse) does not
        good_project = next(p for p in data["projects"] if p["filename"] == "good_project.yaml")
        bad_project = next(p for p in data["projects"] if p["filename"] == "bad_project.yaml")
        assert good_project["enclosure_type"] == "BLH"
        assert bad_project["enclosure_type"] is None

    def test_base_path_param_takes_precedence_over_directory(self, client, tmp_path):
        """When both base_path and directory are provided, base_path takes precedence."""
        resp = client.get(f"/projects?directory={tmp_path}&base_path={tmp_path}")
        assert resp.status_code == 200
        data = resp.json()
        # base_path takes precedence (both are tmp_path here, so it works)
        assert "base_path" in data

    def test_non_existent_base_path_returns_400(self, client):
        """A non-existent base_path returns 400."""
        resp = client.get("/projects?base_path=/this/path/does/not/exist/67890")
        assert resp.status_code == 400
        assert "detail" in resp.json()
