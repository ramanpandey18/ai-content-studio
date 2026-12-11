# tests/conftest.py — isolated fixtures: tmp SQLite DBs, Gemini disabled (mock mode).
import pytest
from fastapi.testclient import TestClient

from app.core import storage
from app.core.config import settings
from app.main import app


@pytest.fixture()
def client(tmp_path, monkeypatch):
    db_file = tmp_path / "studio.db"
    checkpoint_file = tmp_path / "checkpoints.db"
    monkeypatch.setattr(storage, "DB_PATH", db_file)
    monkeypatch.setattr(settings, "db_path", str(db_file))
    monkeypatch.setattr(settings, "checkpoint_db_path", str(checkpoint_file))
    monkeypatch.setattr(settings, "google_api_key", "")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    storage.init_db()
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client
