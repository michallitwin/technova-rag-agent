"""API tests: the agent is mocked, so no LLM or Ollama is needed."""

import json
from dataclasses import replace

import httpx
import ollama
import pytest
from fastapi.testclient import TestClient

from src.api import main

FAKE_RESULT = {
    "answer": "Yes, you can return it until 2026-11-09.",
    "steps": [
        {
            "call": {"tool": "get_order", "args": {"order_id": 1042}},
            "result": {"status": "delivered"},
        }
    ],
    "forced": False,
}


@pytest.fixture
def client() -> TestClient:
    """HTTP client that talks to the app in memory (no real server)."""
    return TestClient(main.app)


@pytest.fixture
def fake_agent(monkeypatch):
    """Replace the real agent with a fake that returns FAKE_RESULT instantly."""
    monkeypatch.setattr(main, "chat", lambda question, conversation_id, customer=None: FAKE_RESULT)


def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ask_returns_answer(client, fake_agent):
    response = client.post("/api/ask", json={"question": "Can I still return order 1042?"})
    assert response.status_code == 200
    assert response.json()["answer"] == FAKE_RESULT["answer"]


def test_ask_passes_customer_from_header(client, monkeypatch):
    # The logged-in customer comes from the X-Customer header, not from the question
    seen = {}

    def spy_agent(question, conversation_id, customer=None):
        seen["customer"] = customer
        return FAKE_RESULT

    monkeypatch.setattr(main, "chat", spy_agent)
    client.post(
        "/api/ask",
        json={"question": "Show me order 1042"},
        headers={"X-Customer": "Maria Garcia"},
    )
    assert seen["customer"] == "Maria Garcia"


def test_conversation_id_is_created_and_then_kept(client, fake_agent):
    first = client.post("/api/ask", json={"question": "Where is order 1042?"}).json()["conversation_id"]
    other = client.post("/api/ask", json={"question": "Where is order 1042?"}).json()["conversation_id"]
    assert first != other
    follow_up = client.post("/api/ask", json={"question": "Can I return it?", "conversation_id": first})
    assert follow_up.json()["conversation_id"] == first


def test_ask_rejects_a_malformed_conversation_id(client, fake_agent):
    response = client.post("/api/ask", json={"question": "Can I return it?", "conversation_id": "x" * 10_000})
    assert response.status_code == 422


def test_unexpected_error_returns_generic_500(monkeypatch):
    # Internal details must stay in the server log, never reach the client
    def broken_agent(question, conversation_id, customer=None):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(main, "chat", broken_agent)
    quiet_client = TestClient(main.app, raise_server_exceptions=False)
    response = quiet_client.post("/api/ask", json={"question": "Can I return order 1042?"})
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error."}
    assert "secret" not in response.text


def test_ask_rejects_blank_question(client):
    response = client.post("/api/ask", json={"question": "     "})
    assert response.status_code == 422


@pytest.mark.parametrize(
    "error",
    [ConnectionError("Ollama is not running"), ollama.ResponseError("model not found", 404), httpx.ReadTimeout("slow")],
)
def test_ask_returns_503_when_llm_is_unavailable(client, monkeypatch, error):
    def broken_agent(question, conversation_id, customer=None):
        raise error

    monkeypatch.setattr(main, "chat", broken_agent)
    response = client.post("/api/ask", json={"question": "Can I still return order 1042?"})
    assert response.status_code == 503


def test_eval_latest_404_without_reports(client, monkeypatch, tmp_path):
    empty_settings = replace(main.settings, eval_results_dir=tmp_path)  # empty folder
    monkeypatch.setattr(main, "settings", empty_settings)
    response = client.get("/api/eval/latest")
    assert response.status_code == 404


def test_eval_latest_with_only_graph_agent(client, monkeypatch, tmp_path):
    # 1. Fake report: only the "graph" agent, no "react"
    report = {
        "model": "llama3.2",
        "hit_at_k": 1.0,
        "agents": {
            "graph": {"summary": {"accuracy": 0.94, "avg_steps": 1.0}},
        },
    }
    (tmp_path / "20261104_1600.json").write_text(json.dumps(report), encoding="utf-8")

    # 2. Point the API at the folder with this one report
    settings_with_report = replace(main.settings, eval_results_dir=tmp_path)
    monkeypatch.setattr(main, "settings", settings_with_report)

    # 3. Call the endpoint and check the status code
    response = client.get("/api/eval/latest")
    assert response.status_code == 200


def test_eval_latest_ignores_adversarial_reports(client, monkeypatch, tmp_path):
    # Regression: "adversarial_*.json" sorts after "2026...json", so the API used to pick it and crash
    report = {
        "model": "llama3.2",
        "hit_at_k": 1.0,
        "agents": {"graph": {"summary": {"accuracy": 0.9, "avg_steps": 1.0}}},
    }
    (tmp_path / "20261118_1800.json").write_text(json.dumps(report), encoding="utf-8")
    (tmp_path / "adversarial_20261118_1757.json").write_text(json.dumps({"agents": {}}), encoding="utf-8")
    monkeypatch.setattr(main, "settings", replace(main.settings, eval_results_dir=tmp_path))

    response = client.get("/api/eval/latest")
    assert response.status_code == 200
    assert response.json()["hit_at_k"] == 1.0


def test_eval_latest_skips_reports_without_the_served_agent(client, monkeypatch, tmp_path):
    # The demo must show the quality of the agent that answers, not of the other one
    for name, agent in [("20261101_1000", "graph"), ("20261102_1000", "react")]:
        report = {"model": "m", "hit_at_k": 1.0, "agents": {agent: {"summary": {"accuracy": 0.9, "avg_steps": 1.0}}}}
        (tmp_path / f"{name}.json").write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(main, "settings", replace(main.settings, eval_results_dir=tmp_path))

    summary = client.get("/api/eval/latest").json()
    assert summary["report"] == "20261101_1000.json"
    assert summary["served_agent"] in summary["agents"]
