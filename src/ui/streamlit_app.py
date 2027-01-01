"""Streamlit demo: a simple UI client of the TechNova API (no agent code imported)."""

import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
REQUEST_TIMEOUT_S = int(os.getenv("UI_TIMEOUT_S", "120"))
EXAMPLE_QUESTIONS = [
    "Can I still return order 1042?",
    "Did order 1047 get free delivery?",
    "How long is the warranty?",
    "Do you ship to Japan?",
    "What did Emma Brown order?",
]
# Simulated login: in production the customer would come from an auth token
CUSTOMERS = [
    "John Smith",
    "Maria Garcia",
    "Anna Kowalski",
    "Piotr Nowak",
    "Emma Brown",
    "Lukas Meyer",
    "Sophie Martin",
]


def ask_agent(question: str, customer: str, conversation_id: str | None) -> dict:
    """Send the question to POST /api/ask as the logged-in customer and return the JSON response."""
    response = requests.post(
        f"{API_URL}/api/ask",
        json={"question": question, "conversation_id": conversation_id},
        headers={"X-Customer": customer},
        timeout=REQUEST_TIMEOUT_S,
    )
    response.raise_for_status()
    return response.json()


def fetch_eval_summary() -> dict | None:
    """Latest evaluation summary from GET /api/eval/latest, or None if unavailable."""
    try:
        response = requests.get(f"{API_URL}/api/eval/latest", timeout=5)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None


def render_sidebar() -> None:
    """Show the agent's evaluation results next to the chat."""
    st.sidebar.header("Agent quality")
    summary = fetch_eval_summary()
    if summary is None:
        st.sidebar.warning("API not reachable or no evaluation report.")
        return
    st.sidebar.metric("Retrieval hit@k", f"{summary['hit_at_k']:.0%}")
    for name, agent in summary["agents"].items():
        label = f"{name} (answers here)" if name == summary["served_agent"] else name
        st.sidebar.subheader(label)
        st.sidebar.metric("Accuracy (golden set)", f"{agent['accuracy']:.0%}")
        st.sidebar.metric("Avg. tool calls", agent["avg_steps"])
    st.sidebar.caption(f"Model: {summary['model']} · report: {summary['report']}")


def render_steps(steps: list[dict]) -> None:
    """Show what the agent did, step by step."""
    with st.expander(f"Agent steps ({len(steps)})"):
        for i, step in enumerate(steps, start=1):
            call = step["call"] or {}
            st.markdown(f"**Step {i}:** `{call.get('tool', 'invalid call')}` {call.get('args', {})}")
            st.json(step["result"], expanded=False)


def start_conversation() -> None:
    """Forget the conversation on the screen; the API gives the next one a new ID."""
    st.session_state.messages = []
    st.session_state.conversation_id = None


def render_message(message: dict) -> None:
    """Show one chat message: a question, an answer with the agent's steps, or an error."""
    with st.chat_message(message["role"]):
        if "error" in message:
            st.error(message["error"])
            return
        st.write(message["content"].replace("$", r"\$"))  # Streamlit reads text between two $ as a formula
        if message.get("forced"):
            st.caption("ℹ️ The code forced the final answer (the model did not finish on its own).")
        if message.get("steps"):
            render_steps(message["steps"])


def get_reply(question: str, customer: str) -> dict:
    """Ask the API and turn the answer or the problem into a chat message."""
    try:
        result = ask_agent(question, customer, st.session_state.conversation_id)
    except requests.HTTPError as err:
        assert err.response is not None  # raise_for_status always sets it
        return {"role": "assistant", "error": f"API error {err.response.status_code}: {error_detail(err.response)}"}
    except requests.RequestException:
        return {"role": "assistant", "error": f"Cannot reach the API at {API_URL}. Is it running?"}
    st.session_state.conversation_id = result["conversation_id"]
    return {"role": "assistant", "content": result["answer"], "steps": result["steps"], "forced": result["forced"]}


def error_detail(response: requests.Response) -> str:
    """Readable reason from an API error; validation errors (422) come as a list."""
    detail = response.json().get("detail")
    return "; ".join(item["msg"] for item in detail) if isinstance(detail, list) else str(detail)


def main() -> None:
    """Page layout: login and quality in the sidebar, the conversation in the middle."""
    st.set_page_config(page_title="TechNova Support Agent", page_icon="🛒")
    st.title("🛒 TechNova Support Agent")
    st.caption("RAG over store policy + SQL orders, LangGraph agent. Demo client of the FastAPI service.")
    if "messages" not in st.session_state:
        start_conversation()

    # Another customer must not see this conversation, so a new login starts a new one
    customer = st.sidebar.selectbox("Logged in as", CUSTOMERS, on_change=start_conversation)
    st.sidebar.caption("Simulated login: the agent only shows this customer's orders.")
    st.sidebar.button("New conversation", on_click=start_conversation)
    render_sidebar()

    question = st.chat_input("Ask about an order or the store policy", max_chars=500)
    examples = st.empty()
    if not st.session_state.messages and not question:
        with examples.container():
            st.write("Try an example:")
            for example in EXAMPLE_QUESTIONS:
                if st.button(example):
                    question = example
    if question:
        examples.empty()

    for message in st.session_state.messages:
        render_message(message)
    if not question:
        return

    asked = {"role": "user", "content": question}
    render_message(asked)
    with st.spinner("The agent is thinking..."):
        reply = get_reply(question, customer)
    render_message(reply)
    st.session_state.messages += [asked, reply]


if __name__ == "__main__":
    main()
