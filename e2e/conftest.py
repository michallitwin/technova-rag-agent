"""Starts the whole app for the end-to-end tests: fake Ollama, the real API and the real UI.

Everything runs on free ports with a temporary database and vector index, so the tests never
touch a running app or its data.
"""

import os
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Thread

import pytest
import requests

from e2e.fake_ollama import create_server

ROOT = Path(__file__).resolve().parents[1]
START_TIMEOUT_S = 60


def free_port() -> int:
    """Ask the system for a port that nothing uses."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextmanager
def running(args: list[str], health_url: str, env: dict[str, str], log_path: Path) -> Iterator[None]:
    """Run a Python module as a server: wait until it is healthy, stop it at the end."""
    with log_path.open("w") as log:
        process = subprocess.Popen([sys.executable, "-m", *args], cwd=ROOT, env=env, stdout=log, stderr=log)
    try:
        wait_until_healthy(process, health_url, log_path)
        yield
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def wait_until_healthy(process: subprocess.Popen, health_url: str, log_path: Path) -> None:
    """Poll the health URL; if the server exits or never answers, fail with its log."""
    deadline = time.monotonic() + START_TIMEOUT_S
    while process.poll() is None and time.monotonic() < deadline:
        try:
            if requests.get(health_url, timeout=1).ok:
                return
        except requests.RequestException:
            pass
        time.sleep(0.2)
    raise RuntimeError(f"No answer from {health_url}. Server log:\n{log_path.read_text()}")


@pytest.fixture(scope="session")
def ollama_url() -> Iterator[str]:
    """URL of the fake Ollama server."""
    with create_server() as server:
        Thread(target=server.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{server.server_port}/api/generate"
        server.shutdown()


@pytest.fixture(scope="session")
def base_url(ollama_url: str, tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """Address of the running UI. Playwright opens relative URLs such as "/" against it."""
    tmp = tmp_path_factory.mktemp("app")
    api_url = f"http://127.0.0.1:{free_port()}"
    ui_url = f"http://127.0.0.1:{free_port()}"
    env = {
        **os.environ,
        "OLLAMA_URL": ollama_url,
        "DB_PATH": str(tmp / "orders.db"),
        "CHROMA_PATH": str(tmp / "chroma"),
        "TODAY": "2026-10-26",  # the sample orders are dated around this day
        "API_URL": api_url,
    }
    # The same setup steps as in the README and the Dockerfile
    for module in ("scripts.create_db", "src.rag.pipeline"):
        subprocess.run([sys.executable, "-m", module], cwd=ROOT, env=env, check=True)

    api = ["uvicorn", "src.api.main:app", "--port", api_url.rsplit(":", 1)[1]]
    ui = ["streamlit", "run", "src/ui/streamlit_app.py", "--server.port", ui_url.rsplit(":", 1)[1]]
    ui += ["--server.address", "127.0.0.1", "--server.headless", "true", "--browser.gatherUsageStats", "false"]
    with (
        running(api, f"{api_url}/api/health", env, tmp / "api.log"),
        running(ui, f"{ui_url}/_stcore/health", env, tmp / "ui.log"),
    ):
        yield ui_url
