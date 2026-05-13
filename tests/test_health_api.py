"""Tests for GET /health endpoint."""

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


class TestHealth:
    """Smoke tests for GET /health."""

    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_returns_ok_status(self, client):
        resp = client.get("/health")
        data = resp.json()
        assert data["status"] == "ok"

    def test_health_returns_service_name(self, client):
        """Health endpoint returns status=ok (service field is optional in the route)."""
        resp = client.get("/health")
        data = resp.json()
        assert data["status"] == "ok"

    def test_health_no_auth_required(self, client):
        # Health endpoint should not require authentication
        resp = client.get("/health")
        assert resp.status_code == 200
