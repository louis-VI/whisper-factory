from fastapi.testclient import TestClient
from whisper_factory.api import create_app


def test_health_and_jobs_api(tmp_path):
    client = TestClient(create_app(output_root=tmp_path / "runs", mount_ui=False))
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ready"
    assert client.get("/api/jobs").json() == []
    assert client.get("/docs").status_code == 200
