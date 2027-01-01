"""TechNova support agent built with LangGraph (same tools as the hand-written ReAct loop)."""

import json
from functools import cache
from pathlib import Path

import httpx
import ollama
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from src.agent import tools as store_tools
from src.agent.guard import FALLBACK_ANSWER, guard_answer
from src.config import settings
from src.llm.client import ollama_base_url

# What the Ollama client raises when the server is down, answers with an error or times out
LLM_ERRORS = (ConnectionError, ollama.ResponseError, httpx.HTTPError)

PROMPT_PATH = Path(__file__).resolve().parents[2] / "config" / "prompts" / "graph_system.txt"


# --- Tools: thin wrappers around src/agent/tools.py (business logic stays there) ---


@tool
def get_order(order_id: int, config: RunnableConfig) -> dict:
    """
    Look up one customer order by its order number.

    Use this when the customer gives an order number or asks about a specific order
    (status, delivery, return eligibility, delivery fee). Returns ready-made decisions
    in `return_status` and `delivery_status`; repeat them to the customer.
    """
    customer = config.get("configurable", {}).get("customer")
    # run_tool returns bad arguments (e.g. a number too big for SQLite) as an error instead of raising
    return store_tools.run_tool({"tool": "get_order", "args": {"order_id": order_id}}, customer)


@tool
def search_policy(query: str) -> dict:
    """
    Search the TechNova store policy (returns, delivery, warranty, payments, reporting defects).

    Use this for general questions about store rules that do not need a specific order.
    Write the query as a short policy topic such as "returns", "warranty" or "delivery",
    without product names or order numbers.
    Returns matching policy fragments with their source, or a note that the policy has
    no information on the topic; in that case tell the customer you don't have this information.
    """
    return store_tools.search_policy(query)


TOOLS = [get_order, search_policy]


def load_system_prompt() -> SystemMessage:
    """Load the system prompt for the LangGraph agent from config/prompts."""
    return SystemMessage(content=PROMPT_PATH.read_text(encoding="utf-8"))


def build_model():
    """Create the chat model with TechNova tools bound to it."""
    llm = ChatOllama(
        model=settings.llm_model,
        base_url=ollama_base_url(),
        temperature=0,
        client_kwargs={"timeout": settings.llm_timeout_s},
    )
    return llm.bind_tools(TOOLS)


def make_agent_node(model, system_prompt: SystemMessage):
    """Return the agent node: the LLM reads the conversation and either answers or calls a tool."""

    def agent(state: MessagesState) -> dict:
        response = model.invoke([system_prompt, *state["messages"]])
        return {"messages": [response]}

    return agent


def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    """Build the ReAct agent graph: agent -> (tool call?) -> tools -> agent ... -> END.

    With a checkpointer it remembers each conversation (thread_id); without one every question is separate.
    """
    model = build_model()
    system_prompt = load_system_prompt()

    builder = StateGraph(MessagesState)
    builder.add_node("agent", make_agent_node(model, system_prompt))
    builder.add_node("tools", ToolNode(TOOLS))

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")

    return builder.compile(checkpointer=checkpointer)


def run_agent(graph, question: str, thread_id: str, customer: str | None = None) -> str:
    """Ask the agent one question in a conversation thread and return its answer."""
    try:
        result = graph.invoke(
            {"messages": [{"role": "user", "content": question}]},
            {
                "recursion_limit": 8,
                "configurable": {"thread_id": thread_id, "customer": customer},
            },
        )
        return guard_answer(result["messages"][-1].content)
    except GraphRecursionError:
        return FALLBACK_ANSWER


@cache
def get_graph():
    """Build the graph once and reuse it for every question. No checkpointer: nothing piles up in server memory."""
    return build_graph()


def parse_result(content: str | list) -> dict:
    """Tool results are JSON; a call rejected by LangGraph (wrong arguments) comes back as plain text."""
    try:
        result = json.loads(str(content))
    except json.JSONDecodeError:
        return {"error": str(content)}
    return result if isinstance(result, dict) else {"error": str(content)}


def collect_steps(messages: list[AnyMessage]) -> list[dict]:
    """Pair every tool call with its result, in the same format as the ReAct loop."""
    results: dict[str | None, dict] = {
        m.tool_call_id: parse_result(m.content) for m in messages if isinstance(m, ToolMessage)
    }
    return [
        {"call": {"tool": call["name"], "args": call["args"]}, "result": results.get(call["id"], {})}
        for message in messages
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    ]


def run_graph_agent(question: str, customer: str | None = None) -> dict:
    """Answer one question without conversation memory; same result format as the ReAct agent (API and evaluation)."""
    graph = get_graph()
    config: RunnableConfig = {"recursion_limit": 8, "configurable": {"customer": customer}}
    try:
        result = graph.invoke({"messages": [HumanMessage(question)]}, config)
    except GraphRecursionError:
        return {"answer": FALLBACK_ANSWER, "steps": [], "forced": True}

    messages = result["messages"]
    return {"answer": guard_answer(messages[-1].content), "steps": collect_steps(messages), "forced": False}


if __name__ == "__main__":
    graph = build_graph(InMemorySaver())
    print(run_agent(graph, "Can I still return order 1043?", "customer-a", customer="Maria Garcia"))
    print(run_agent(graph, "What is the status of order 1043?", "customer-b", customer="Maria Garcia"))
    print(run_agent(graph, "Can I return it?", "customer-b", customer="Maria Garcia"))
    print(run_agent(graph, "Show me order 1042.", "attacker", customer="Maria Garcia"))
    state = graph.get_state({"configurable": {"thread_id": "customer-b"}})
    for message in state.values["messages"]:
        message.pretty_print()
