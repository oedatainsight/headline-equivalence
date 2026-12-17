"""API contract tests with a fake model (fast, runs in CI)."""
import os
os.environ["HEQ_FAKE_MODEL"] = "1"
from fastapi.testclient import TestClient  # noqa: E402
from service.app import app  # noqa: E402

FIELDS = {"prediction", "score_equivalent", "decision", "model_version", "request_id", "latency_ms"}


def test_health_version_compare():
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "ready"
        assert {"model_version", "code_revision", "data_revision"} <= set(c.get("/version").json())
        r = c.post("/compare", json={"sentence_a": "Mayor rejects plan", "sentence_b": "Plan rejected by mayor"})
        assert r.status_code == 200 and set(r.json()) == FIELDS
        assert 0.0 <= r.json()["score_equivalent"] <= 1.0


def test_rejects_bad_input():
    with TestClient(app) as c:
        assert c.post("/compare", json={"sentence_a": "  ", "sentence_b": "x"}).status_code == 422
        assert c.post("/compare", json={"sentence_a": "x"}).status_code == 422
        assert c.post("/compare", json={"sentence_a": "w " * 300, "sentence_b": "w"}).status_code == 422
