"""API tests for /registry CRUD endpoints."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

_GDB1 = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_GDB1))

import pytest
from fastapi.testclient import TestClient

from pyhorn_api.app import app


# ─── Fake RegistryEntry ───────────────────────────────────────────────────────

def make_entry(
    name="test_driver",
    kind="driver",
    description="A test driver",
    tags=None,
    file_path="/tmp/test_driver.yaml",
):
    from pyhorn_registry import RegistryEntry
    tags = tags or []
    return RegistryEntry(
        name=name,
        kind=kind,
        description=description,
        tags=tags,
        created="2025-01-01T00:00:00",
        modified="2025-01-01T00:00:00",
        file_path=file_path,
    )


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def mock_reg():
    """Return a MagicMock that behaves like a populated Registry."""
    reg = MagicMock()
    reg.list.return_value = [make_entry(), make_entry(name="proj1", kind="project")]
    reg.get.side_effect = {
        "test_driver": make_entry(),
        "proj1": make_entry(name="proj1", kind="project"),
    }.get
    reg.add.return_value = make_entry()
    reg.remove.side_effect = None  # succeeds silently
    reg.update_metadata.return_value = make_entry()
    reg.load_yaml.return_value = {"name": "test_driver", "fs": 43.0}
    reg.save_yaml.side_effect = None
    reg.resolve_path.return_value = Path("/tmp/test_driver.yaml")
    return reg


# ─── Tests ────────────────────────────────────────────────────────────────────

class TestRegistryList:
    """Tests for GET /registry/."""

    def test_list_all(self, client, mock_reg):
        with patch("pyhorn_api.routes.registry._reg", return_value=mock_reg):
            resp = client.get("/registry/")
        assert resp.status_code == 200
        data = resp.json()
        assert isinstance(data, list)
        assert len(data) == 2

    def test_list_filter_by_kind(self, client, mock_reg):
        mock_reg.list.return_value = [make_entry(kind="driver")]
        with patch("pyhorn_api.routes.registry._reg", return_value=mock_reg):
            resp = client.get("/registry/?kind=driver")
        assert resp.status_code == 200
        data = resp.json()
        assert all(e["kind"] == "driver" for e in data)
        mock_reg.list.assert_called_once_with(kind="driver")


class TestRegistryGet:
    """Tests for GET /registry/{name}."""

    def test_get_existing(self, client, mock_reg):
        with patch("pyhorn_api.routes.registry._reg", return_value=mock_reg):
            resp = client.get("/registry/test_driver")
        assert resp.status_code == 200
        data = resp.json()
        assert data["name"] == "test_driver"
        assert data["kind"] == "driver"

    def test_get_missing_404(self, client, mock_reg):
        mock_reg.get.return_value = None
        with patch("pyhorn_api.routes.registry._reg", return_value=mock_reg):
            resp = client.get("/registry/nonexistent")
        assert resp.status_code == 404
        assert "No entry named" in resp.json()["detail"]


class TestRegistryAdd:
    """Tests for POST /registry/add."""

    def test_add_valid(self, client, mock_reg, tmp_path):
        fake_file = tmp_path / "new_driver.yaml"
        fake_file.write_text("name: new_driver\nfs: 43\n")
        with patch("pyhorn_api.routes.registry._reg", return_value=mock_reg):
            resp = client.post("/registry/add", json={
                "name": "new_driver",
                "kind": "driver",
                "description": "Brand new",
                "tags": ["new"],
                "file_path": str(fake_file),
            })
        assert resp.status_code == 200
        data = resp.json()
        assert "name" in data

    def test_add_file_not_found_400(self, client, mock_reg):
        with patch("pyhorn_api.routes.registry._reg", return_value=mock_reg):
            resp = client.post("/registry/add", json={
                "name": "bad",
                "kind": "driver",
                "file_path": "/nonexistent/path.yaml",
            })
        assert resp.status_code == 400
        assert "File not found" in resp.json()["detail"]

    def test_add_conflict_409(self, client, mock_reg, tmp_path):
        fake_file = tmp_path / "dup.yaml"
        fake_file.write_text("name: dup\nfs: 43\n")
        mock_reg.add.side_effect = ValueError("Already exists")
        with patch("pyhorn_api.routes.registry._reg", return_value=mock_reg):
            resp = client.post("/registry/add", json={
                "name": "dup",
                "kind": "driver",
                "file_path": str(fake_file),
            })
        assert resp.status_code == 409
        assert "Already exists" in resp.json()["detail"]


class TestRegistryDelete:
    """Tests for DELETE /registry/{name}."""

    def test_delete_ok(self, client, mock_reg):
        with patch("pyhorn_api.routes.registry._reg", return_value=mock_reg):
            resp = client.delete("/registry/test_driver")
        assert resp.status_code == 200
        assert resp.json()["ok"] is True

    def test_delete_missing_404(self, client, mock_reg):
        mock_reg.remove.side_effect = KeyError("not found")
        with patch("pyhorn_api.routes.registry._reg", return_value=mock_reg):
            resp = client.delete("/registry/nonexistent")
        assert resp.status_code == 404
        assert "No entry named" in resp.json()["detail"]


class TestRegistryUpdateMetadata:
    """Tests for PATCH /registry/{name}/metadata."""

    def test_update_tags(self, client, mock_reg):
        with patch("pyhorn_api.routes.registry._reg", return_value=mock_reg):
            resp = client.patch("/registry/test_driver/metadata", json={
                "tags": ["updated", "new"],
            })
        assert resp.status_code == 200
        data = resp.json()
        assert "name" in data

    def test_update_missing_404(self, client, mock_reg):
        mock_reg.update_metadata.side_effect = KeyError("not found")
        with patch("pyhorn_api.routes.registry._reg", return_value=mock_reg):
            resp = client.patch("/registry/nonexistent/metadata", json={
                "tags": ["test"],
            })
        assert resp.status_code == 404
        assert "No entry named" in resp.json()["detail"]


class TestRegistryFileOperations:
    """Tests for GET /registry/{name}/file and PUT /registry/{name}/file."""

    def test_get_file_ok(self, client, mock_reg):
        mock_reg.get.return_value = make_entry(name="test_driver", kind="driver")
        with patch("pyhorn_api.routes.registry._reg", return_value=mock_reg):
            resp = client.get("/registry/test_driver/file")
        assert resp.status_code == 200
        data = resp.json()
        assert data["name"] == "test_driver"
        assert data["kind"] == "driver"
        assert "data" in data

    def test_get_file_missing_404(self, client, mock_reg):
        mock_reg.load_yaml.side_effect = FileNotFoundError("not found")
        with patch("pyhorn_api.routes.registry._reg", return_value=mock_reg):
            resp = client.get("/registry/nonexistent/file")
        assert resp.status_code == 404

    def test_save_file_ok(self, client, mock_reg):
        with patch("pyhorn_api.routes.registry._reg", return_value=mock_reg):
            resp = client.put(
                "/registry/test_driver/file",
                json={"fs": 44.0, "qts": 0.27},
            )
        assert resp.status_code == 200
        assert resp.json()["ok"] is True

    def test_save_file_missing_404(self, client, mock_reg):
        mock_reg.save_yaml.side_effect = FileNotFoundError("not found")
        with patch("pyhorn_api.routes.registry._reg", return_value=mock_reg):
            resp = client.put(
                "/registry/nonexistent/file",
                json={"fs": 44.0},
            )
        assert resp.status_code == 404


class TestRegistryResolve:
    """Tests for GET /registry/{name}/resolve."""

    def test_resolve_ok(self, client, mock_reg):
        with patch("pyhorn_api.routes.registry._reg", return_value=mock_reg):
            resp = client.get("/registry/test_driver/resolve")
        assert resp.status_code == 200
        data = resp.json()
        assert data["name"] == "test_driver"
        assert "path" in data

    def test_resolve_missing_404(self, client, mock_reg):
        mock_reg.resolve_path.return_value = None
        with patch("pyhorn_api.routes.registry._reg", return_value=mock_reg):
            resp = client.get("/registry/nonexistent/resolve")
        assert resp.status_code == 404
        assert "No entry named" in resp.json()["detail"]
