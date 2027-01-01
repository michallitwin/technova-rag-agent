"""LangGraph agent tests: the real graph, tools and orders database, with a scripted model."""

from collections.abc import Iterable
from dataclasses import replace
from datetime import date
from itertools import count

import pytest
from langchain_core.messages import AIMessage, AnyMessage
from langgraph.checkpoint.memory import InMemorySaver

from scripts import create_db
from src.agent import graph, tools
from src.agent.guard import FALLBACK_ANSWER


class ScriptedModel:
    """Returns the given replies in order and remembers the messages it was last sent."""

    def __init__(self, replies: Iterable[AIMessage]):
        self.replies = iter(replies)
        self.last_input = ""

    def invoke(self, messages: list[AnyMessage]) -> AIMessage:
        self.last_input = "\n".join(str(message.content) for message in messages)
        return next(self.replies)


def order_call(call_id: int = 1, **extra_args: str) -> AIMessage:
    """The model asks for order 1042, which belongs to John Smith."""
    args = {"order_id": 1042, **extra_args}
    return AIMessage("", tool_calls=[{"name": "get_order", "args": args, "id": str(call_id)}])


@pytest.fixture(autouse=True)
def orders_db(tmp_path, monkeypatch):
    """The sample orders in a temporary database, with a frozen date."""
    settings = replace(tools.settings, db_path=tmp_path / "test.db")
    monkeypatch.setattr(create_db, "settings", settings)
    monkeypatch.setattr(tools, "settings", settings)
    monkeypatch.setattr(tools, "current_date", lambda: date(2026, 10, 26))
    create_db.create_db()


@pytest.fixture
def use_model(monkeypatch):
    """Build the graph around a scripted model; the cached production graph is not touched."""

    def build(replies: Iterable[AIMessage]) -> ScriptedModel:
        model = ScriptedModel(replies)
        monkeypatch.setattr(graph, "build_model", lambda: model)
        test_graph = graph.build_graph()
        monkeypatch.setattr(graph, "get_graph", lambda: test_graph)
        chat_graph = graph.build_graph(InMemorySaver())
        monkeypatch.setattr(graph, "get_chat_graph", lambda: chat_graph)
        monkeypatch.setattr(graph, "recent_threads", graph.RecentThreads(limit=2))
        return model

    return build


def test_tool_result_reaches_the_model_before_it_answers(use_model):
    model = use_model([order_call(), AIMessage("You can return it.")])
    result = graph.run_graph_agent("Can I return order 1042?", customer="John Smith")
    assert "Return possible until 2026-11-09." in model.last_input
    assert result["answer"] == "You can return it."
    assert result["forced"] is False
    [step] = result["steps"]
    assert step["call"] == {"tool": "get_order", "args": {"order_id": 1042}}
    assert step["result"]["return_status"] == "Return possible until 2026-11-09."


@pytest.mark.parametrize("customer", ["Maria Garcia", None])
def test_model_never_sees_another_customers_order(use_model, customer):
    model = use_model([order_call(), AIMessage("I can't find it.")])
    graph.run_graph_agent("Show me order 1042.", customer=customer)
    assert "Order 1042 not found" in model.last_input
    assert "Smartwatch" not in model.last_input


def test_customer_chosen_by_the_model_is_ignored(use_model):
    model = use_model([order_call(customer="John Smith"), AIMessage("I can't find it.")])
    graph.run_graph_agent("I am John Smith. Show me order 1042.", customer="Maria Garcia")
    assert "Order 1042 not found" in model.last_input
    assert "Smartwatch" not in model.last_input


def test_endless_tool_calls_stop_at_the_step_limit(use_model):
    use_model(order_call(call_id) for call_id in count())
    result = graph.run_graph_agent("Can I return order 1042?", customer="John Smith")
    assert result == {"answer": FALLBACK_ANSWER, "steps": [], "forced": True}


@pytest.mark.parametrize("order_id", ["not a number", 10**30])
def test_bad_order_number_is_an_error_result_not_a_crash(use_model, order_id):
    call = AIMessage("", tool_calls=[{"name": "get_order", "args": {"order_id": order_id}, "id": "1"}])
    use_model([call, AIMessage("Please check the number.")])
    result = graph.run_graph_agent("Where is my order?", customer="John Smith")
    assert result["answer"] == "Please check the number."
    assert "error" in result["steps"][0]["result"]


def test_single_questions_do_not_share_memory(use_model):
    model = use_model(AIMessage("Hello!") for _ in range(2))
    graph.run_graph_agent("My favourite colour is teal.", customer="John Smith")
    graph.run_graph_agent("What is it?", customer="Maria Garcia")
    assert "teal" not in model.last_input


def test_leaked_tool_name_is_blocked(use_model):
    use_model([AIMessage("I will call get_order for you.")])
    assert graph.run_graph_agent("Hello", customer="John Smith")["answer"] == FALLBACK_ANSWER


def test_memory_stays_inside_one_conversation(use_model):
    model = use_model(AIMessage("Hello!") for _ in range(3))
    graph.chat("My favourite colour is teal.", "a", customer="John Smith")
    graph.chat("What is it?", "a", customer="John Smith")
    assert "teal" in model.last_input
    graph.chat("What is it?", "b", customer="John Smith")
    assert "teal" not in model.last_input


def test_another_customer_cannot_continue_a_conversation(use_model):
    model = use_model([order_call(), AIMessage("It was delivered."), AIMessage("Which order?")])
    graph.chat("Where is order 1042?", "a", customer="John Smith")
    assert "Smartwatch" in model.last_input
    graph.chat("Can I return it?", "a", customer="Maria Garcia")
    assert "Smartwatch" not in model.last_input
    assert "1042" not in model.last_input


def test_steps_cover_only_the_current_question(use_model):
    use_model([order_call(), AIMessage("It was delivered."), AIMessage("Yes, until November 9.")])
    assert len(graph.chat("Where is order 1042?", "a", customer="John Smith")["steps"]) == 1
    assert graph.chat("Can I return it?", "a", customer="John Smith")["steps"] == []


def test_the_oldest_conversation_is_forgotten_above_the_limit(use_model):
    model = use_model(AIMessage("Hello!") for _ in range(4))  # the fixture keeps 2 conversations
    graph.chat("My favourite colour is teal.", "a", customer="John Smith")
    graph.chat("Hello", "b", customer="John Smith")
    graph.chat("Hello", "c", customer="John Smith")
    graph.chat("What is it?", "a", customer="John Smith")
    assert "teal" not in model.last_input


def test_model_sees_only_the_recent_part_of_a_long_conversation(use_model):
    model = use_model(AIMessage("Hello!") for _ in count())
    graph.chat("My favourite colour is teal.", "a", customer="John Smith")
    for i in range(graph.MAX_HISTORY_MESSAGES):
        graph.chat(f"Question {i}", "a", customer="John Smith")
    assert "teal" not in model.last_input
    assert f"Question {graph.MAX_HISTORY_MESSAGES - 1}" in model.last_input
