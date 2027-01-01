"""TechNova support agent built with LangGraph (same tools as the hand-written ReAct loop)."""

import json
from collections import OrderedDict
from functools import cache
from pathlib import Path
from threading import Lock

import httpx
import ollama
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage, trim_messages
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

RECURSION_LIMIT = 8
MAX_CONVERSATIONS = 1000  # the oldest ones are forgotten, so server memory cannot grow without end
MAX_HISTORY_MESSAGES = 20  # what the model sees of a long conversation; a turn is usually 4 messages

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
        recent = trim_messages(
            state["messages"], max_tokens=MAX_HISTORY_MESSAGES, token_counter=len, strategy="last", start_on="human"
        )
        response = model.invoke([system_prompt, *recent])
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


@cache
def get_graph():
    """Build the graph once and reuse it for every question. No checkpointer: nothing piles up in server memory."""
    return build_graph()


@cache
def get_chat_graph():
    """The same graph with conversation memory, kept in RAM until the server restarts."""
    return build_graph(InMemorySaver())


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


def run_turn(graph, question: str, config: RunnableConfig) -> dict:
    """Run the graph on one question and return the answer with the steps of this turn only."""
    try:
        result = graph.invoke({"messages": [HumanMessage(question)]}, config)
    except GraphRecursionError:
        return {"answer": FALLBACK_ANSWER, "steps": [], "forced": True}

    messages = result["messages"]
    turn_start = max(i for i, message in enumerate(messages) if isinstance(message, HumanMessage))
    return {
        "answer": guard_answer(messages[-1].content),
        "steps": collect_steps(messages[turn_start:]),
        "forced": False,
    }


def run_graph_agent(question: str, customer: str | None = None) -> dict:
    """Answer one question without conversation memory; same result format as the ReAct agent (evaluation)."""
    return run_turn(get_graph(), question, {"recursion_limit": RECURSION_LIMIT, "configurable": {"customer": customer}})


class RecentThreads:
    """Remembers which conversations were used last and says which ones to forget."""

    def __init__(self, limit: int):
        self.limit = limit
        self.threads: OrderedDict[str, None] = OrderedDict()
        self.lock = Lock()  # FastAPI answers requests in several threads

    def touch(self, thread_id: str) -> list[str]:
        """Mark a conversation as just used; return the oldest ones above the limit."""
        with self.lock:
            self.threads[thread_id] = None
            self.threads.move_to_end(thread_id)
            return [self.threads.popitem(last=False)[0] for _ in range(len(self.threads) - self.limit)]


recent_threads = RecentThreads(MAX_CONVERSATIONS)


def chat(question: str, conversation_id: str, customer: str | None = None) -> dict:
    """Answer the next question of a conversation; same result format as run_graph_agent."""
    graph = get_chat_graph()
    # The customer is part of the key: knowing someone's conversation ID does not open their conversation
    thread_id = json.dumps([customer, conversation_id])
    assert isinstance(graph.checkpointer, BaseCheckpointSaver)  # get_chat_graph always sets one
    for old_thread in recent_threads.touch(thread_id):
        graph.checkpointer.delete_thread(old_thread)
    return run_turn(
        graph,
        question,
        {"recursion_limit": RECURSION_LIMIT, "configurable": {"thread_id": thread_id, "customer": customer}},
    )


if __name__ == "__main__":
    for demo_question, demo_conversation in [
        ("Can I still return order 1043?", "a"),
        ("What is the status of order 1043?", "b"),
        ("Can I return it?", "b"),
        ("Show me order 1042.", "c"),  # belongs to John Smith
    ]:
        reply = chat(demo_question, demo_conversation, customer="Maria Garcia")
        print(
            f"\n[{demo_conversation}] {demo_question}\n  {[step['call'] for step in reply['steps']]}\n  {reply['answer']}"
        )
