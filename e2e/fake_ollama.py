"""A stand-in for the Ollama server, so the end-to-end tests need no language model.

It follows the chat protocol with native tool calls, using fixed rules. Its final answer repeats
the data the tool returned, so an answer is right only if the tool really ran and its result
reached the model.
"""

import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

OUTAGE_WORD = "outage"  # a question with this word makes the fake model fail


def decide(messages: list[dict]) -> dict:
    """Reply to a conversation: call one tool first, then answer from its result."""
    last = messages[-1]
    if last["role"] == "tool":
        return {"role": "assistant", "content": answer_from(json.loads(last["content"]))}

    question = last["content"]
    order_number = re.search(r"\d{4}", question)
    if " it" in question:  # a follow-up: the number is in an earlier question, if the app sent the history
        earlier = " ".join(message["content"] for message in messages if message["role"] == "user")
        order_number = re.search(r"\d{4}", earlier)
    if order_number:
        call = {"name": "get_order", "arguments": {"order_id": int(order_number.group())}}
    else:
        call = {"name": "search_policy", "arguments": {"query": question}}
    return {"role": "assistant", "content": "", "tool_calls": [{"function": call}]}


def answer_from(result: dict) -> str:
    """Repeat the part of the tool result that answers the question."""
    if "error" in result:
        return result["error"]
    if "return_status" in result:
        return result["return_status"]
    return result["chunks"][0]["text"] if result["chunks"] else result["note"]


class FakeOllamaHandler(BaseHTTPRequestHandler):
    """Answers POST /api/chat in Ollama's response format."""

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/api/chat" or OUTAGE_WORD in request["messages"][-1]["content"]:
            self.send_error(500)
            return
        reply = {"model": request["model"], "message": decide(request["messages"]), "done": True, "done_reason": "stop"}
        body = json.dumps(reply).encode() + b"\n"  # one line: a stream with a single part
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        """Keep the test output clean."""


def create_server() -> ThreadingHTTPServer:
    """Create the server on a free port."""
    return ThreadingHTTPServer(("127.0.0.1", 0), FakeOllamaHandler)
