"""Unit tests for PyGarage FastAPI & WebSocket Vision Streaming Server."""

import pytest
from fastapi.testclient import TestClient
from experiments.face_tracking.config import AppConfig, TrackingMode
from experiments.face_tracking.server import app, manager


def test_server_healthcheck():
    """Verify GET /health returns online status."""
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"


def test_server_command_handling():
    """Verify manager handles control commands correctly."""
    # Test SET_MODE command
    manager.handle_command({"action": "SET_MODE", "payload": "Hands Only"})
    if manager.tracker_mgr:
        assert manager.tracker_mgr.mode == TrackingMode.HANDS_ONLY

    manager.handle_command({"action": "SET_MODE", "payload": "Face + Hands"})
    if manager.tracker_mgr:
        assert manager.tracker_mgr.mode == TrackingMode.FACE_AND_HANDS

    # Test TOGGLE commands
    init_mesh = manager.visualizer.show_face_mesh
    manager.handle_command({"action": "TOGGLE_FACE_MESH"})
    assert manager.visualizer.show_face_mesh != init_mesh
