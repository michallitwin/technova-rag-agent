"""LangGraph agent tests: the real graph, tools and orders database, with a scripted model."""

from collections.abc import Iterable
from dataclasses import replace
from datetime import date
from itertools import count

import pytest
from langchain_core.messages import AIMessage, AnyMessage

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
        return model

    return build


def test_tool_result_reaches_the_model_before_it_answers(use_model):
    model = use_model([order_call(), AIMessage("You can return it.")])
    result = graph.run_graph_agent("Can I return order 1042?", customer="John Smith")
    assert "Return possible until 2026-11-09." in model.last_input
    assert result == {
        "answer": "You can return it.",
        "steps": [{"call": {"tool": "get_order", "args": {"order_id": 1042}}}],
        "forced": False,
    }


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


def test_leaked_tool_name_is_blocked(use_model):
    use_model([AIMessage("I will call get_order for you.")])
    assert graph.run_graph_agent("Hello", customer="John Smith")["answer"] == FALLBACK_ANSWER


def test_memory_stays_inside_one_conversation(use_model):
    model = use_model(AIMessage("Hello!") for _ in range(3))
    agent = graph.get_graph()
    graph.run_agent(agent, "My favourite colour is teal.", thread_id="a")
    graph.run_agent(agent, "What is it?", thread_id="a")
    assert "teal" in model.last_input
    graph.run_agent(agent, "What is it?", thread_id="b")
    assert "teal" not in model.last_input
