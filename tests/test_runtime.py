"""Runtime info tests: Ollama is mocked, so they need no server."""

import requests

from src.eval import runtime
from src.eval.run_eval import format_runtime

TAGS = {
    "models": [
        {"name": "qwen2.5:7b", "digest": "845dbda0ea48"},
        {"name": "llama3.2:latest", "digest": "a80c4f17acd5"},
    ]
}


class FakeResponse:
    def __init__(self, data):
        self.data = data

    def json(self):
        return self.data


def fake_get(url, timeout):
    return FakeResponse({"version": "0.40.13"} if url.endswith("/api/version") else TAGS)


def test_model_without_tag_matches_latest(monkeypatch):
    monkeypatch.setattr(runtime.requests, "get", fake_get)
    assert runtime.ollama_info("llama3.2") == {
        "ollama_version": "0.40.13",
        "model": "llama3.2:latest",
        "model_digest": "a80c4f17acd5",
    }


def test_model_with_tag_is_kept(monkeypatch):
    monkeypatch.setattr(runtime.requests, "get", fake_get)
    assert runtime.ollama_info("qwen2.5:7b")["model_digest"] == "845dbda0ea48"


def test_missing_model_has_no_digest(monkeypatch):
    monkeypatch.setattr(runtime.requests, "get", fake_get)
    info = runtime.ollama_info("mistral")
    assert info["ollama_version"] == "0.40.13"
    assert info["model_digest"] is None


def test_unreachable_ollama_does_not_stop_the_evaluation(monkeypatch):
    def down(url, timeout):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(runtime.requests, "get", down)
    info = runtime.runtime_info("llama3.2")
    assert info["ollama_version"] is None
    assert info["model_digest"] is None
    assert info["platform"]
    assert info["run_at"]


def test_summary_line_for_old_reports_without_runtime():
    assert format_runtime(None) == "Runtime: not recorded"
