"""A stand-in for the Ollama server, so the end-to-end tests need no language model.

It follows the ReAct protocol with fixed rules. Its final answer repeats the data the tool
returned, so an answer is right only if the tool really ran and its result reached the model.
"""

import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

OUTAGE_WORD = "outage"  # a question with this word makes the fake model fail


def decide(prompt: str) -> dict:
    """Reply to a ReAct prompt: call one tool first, then answer from its result."""
    question = prompt.splitlines()[0].removeprefix("Question: ")
    tool_result = re.search(r"^Step 1 result: (.*)$", prompt, flags=re.MULTILINE)
    if tool_result:
        return {"final_answer": answer_from(json.loads(tool_result.group(1)))}

    order_number = re.search(r"\d{4}", question)
    if order_number:
        return {"tool": "get_order", "args": {"order_id": int(order_number.group())}}
    return {"tool": "search_policy", "args": {"query": question}}


def answer_from(result: dict) -> str:
    """Repeat the part of the tool result that answers the question."""
    if "error" in result:
        return result["error"]
    if "return_status" in result:
        return result["return_status"]
    return result["chunks"][0]["text"] if result["chunks"] else result["note"]


class FakeOllamaHandler(BaseHTTPRequestHandler):
    """Answers POST /api/generate in Ollama's response format."""

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if OUTAGE_WORD in request["prompt"]:
            self.send_error(500)
            return
        body = json.dumps({"response": json.dumps(decide(request["prompt"]))}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        """Keep the test output clean."""


def create_server() -> ThreadingHTTPServer:
    """Create the server on a free port."""
    return ThreadingHTTPServer(("127.0.0.1", 0), FakeOllamaHandler)
