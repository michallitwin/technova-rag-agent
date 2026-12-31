"""Describe where an evaluation ran: machine, Ollama version and the exact model build.

The same model, code and temperature 0 gave different answers on two machines and
after an Ollama update, so every report records its runtime. Nothing here may stop
an evaluation: a value that cannot be read is saved as None.
"""

import platform
import subprocess
from datetime import datetime
from pathlib import Path

import requests

from src.llm.client import ollama_base_url

TIMEOUT_S = 5


def cpu_name() -> str | None:
    """CPU model name; platform.processor() alone is empty or just "arm" on many systems."""
    system = platform.system()
    try:
        if system == "Darwin":
            result = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=TIMEOUT_S,
                check=True,
            )
            return result.stdout.strip() or None
        if system == "Linux":
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or None


def with_tag(model: str) -> str:
    """Ollama lists models with a tag: "llama3.2" is "llama3.2:latest"."""
    return model if ":" in model else f"{model}:latest"


def ollama_info(model: str) -> dict:
    """Ollama server version and the digest of the given model, None where unavailable."""
    info = {"ollama_version": None, "model": with_tag(model), "model_digest": None}
    base = ollama_base_url()
    try:
        info["ollama_version"] = requests.get(f"{base}/api/version", timeout=TIMEOUT_S).json().get("version")
        models = requests.get(f"{base}/api/tags", timeout=TIMEOUT_S).json().get("models", [])
    except (requests.RequestException, ValueError):
        return info
    for entry in models:
        if entry.get("name") == info["model"]:
            info["model_digest"] = entry.get("digest")
    return info


def runtime_info(model: str) -> dict:
    """Run time, machine and Ollama details for one report (inside Docker: the container, not the host)."""
    return {
        "run_at": f"{datetime.now():%Y-%m-%dT%H:%M:%S}",
        "platform": platform.platform(),
        "cpu": cpu_name(),
        **ollama_info(model),
    }
