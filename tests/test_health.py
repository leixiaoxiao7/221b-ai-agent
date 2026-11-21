from fastapi.testclient import TestClient

from agent import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_query_echoes_text():
    response = client.post("/query", json={"text": "trace HK001"})
    assert response.status_code == 200
    assert response.json() == {"result": "Received: trace HK001"}
