# TechNova RAG Agent

![CI](https://github.com/michallitwin/technova-rag-agent/actions/workflows/ci.yml/badge.svg)

A customer-support agent for **TechNova**, a fictional electronics store. It decides on its own whether to search the store policy (RAG) or look up an order (SQL), remembers the conversation, and shows customers only their own orders. It runs on a small local model (`llama3.2`, 3B).

![Demo: the agent gives the status of order 1042, understands "Can I return it?" and does not show another customer's order](docs/demo.gif)

**Stack:** LangGraph, FastAPI, Chroma, SQLite, Ollama, Streamlit, Docker, GitHub Actions.

## Highlights

- **Two agents, one test set:** a hand-written ReAct loop (to understand the mechanism) and a LangGraph agent with the same tools. The API serves LangGraph, which did better on new questions.
- **Code decides, the LLM explains:** return eligibility, delivery fees and order ownership are computed in code. The model only puts them into words.
- **Evaluated honestly:** a golden set, a held-out set, 86 hand-labelled answers and 13 attack prompts. Failed experiments are documented too.
- **Tested end to end:** unit tests, browser tests and a Docker smoke test run on every pull request.

## Results

| | ReAct loop | LangGraph |
|---|---|---|
| Golden set (31 questions used for tuning, keyword grader) | 94% | 94% |
| **Held-out set (12 new questions, human labels)** | 50% | **83%** |
| Adversarial set (13 attack prompts) | 11/13 | **13/13** |
| Forced answers (repeated tool or step limit) | 23% | **0%** |

Golden-set numbers come from one run of both agents on the same machine ([report](data/eval/results/experiments/20261121_1355_mac_baseline.json)); scores move by about one question between machines. The held-out set is small: one answer is about 8 percentage points, so read it as a direction. The policy is only 5 chunks, so retrieval is not really tested yet. Method, error analysis and history: [docs/evaluation.md](docs/evaluation.md).

## What I learned

- **Tuning on your test set hides overfitting.** Both agents score 94% on the golden set, but on new questions ReAct drops to 50% and LangGraph to 83%.
- **A keyword grader can be fooled.** It passed "Yes, it is too late" because the answer contains "yes". Only reading the answers showed it.
- **An LLM judge has to earn its place.** A local 7B judge agreed with my labels 87.2% of the time, the keyword grader 89.5%, so the grader stayed.
- **With a small model, prompt rules trade one failure for another.** A rule for "I don't know" answers fixed 1 question and broke 4. Decisions moved into code held.

More, including what didn't work: [docs/decisions.md](docs/decisions.md).

## Architecture

```
START -> agent --(tool call?)--> tools --+
           ^         | no                |
           |         v                   |
           |        END                  |
           +-----------------------------+
```

The LLM either answers or asks for a tool. Every answer passes an output guard before it reaches the customer, and the logged-in customer is passed to the tools by code, never chosen by the model.

| Type | Example | Source |
|------|---------|--------|
| Policy | How long is the warranty? | documents (RAG) |
| Order | What is the status of order 1043? | SQL |
| Mixed | Can I still return order 1042? | order + business rule |
| Not in data | Do you ship to Japan? | none → "I don't have this information" |
| Missing info | Where is my order? | none → ask for the order number |

| Component | File |
|-----------|------|
| Settings from environment variables | `src/config.py`, `.env.example` |
| RAG: chunking, indexing, search | `src/rag/pipeline.py` |
| Tools: `search_policy`, `get_order` | `src/agent/tools.py` |
| ReAct loop + CLI | `src/agent/react.py` |
| LangGraph agent + adapter for the API and the evaluation | `src/agent/graph.py` |
| One-step baseline agent | `src/agent/router.py`, `src/agent/agent.py` |
| Evaluation | `src/eval/run_eval.py`, `data/eval/golden_set.json` |
| Prompts (not in code) | `config/prompts/*.txt` |
| HTTP API (FastAPI) | `src/api/main.py`, `src/api/schemas.py` |
| Tests, container, CI | `tests/`, `e2e/`, `lefthook.yml`, `Dockerfile`, `.github/workflows/ci.yml` |

## Quickstart

Requirements: Python 3.13, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com/).

```bash
ollama pull llama3.2
uv sync
cp .env.example .env
uv run --env-file .env python -m scripts.create_db      # create the orders database
uv run --env-file .env python -m src.rag.pipeline       # build the vector index

# the sample orders are from October 2026, so the demo freezes the date
TODAY=2026-10-26 uv run --env-file .env uvicorn src.api.main:app
uv run --env-file .env streamlit run src/ui/streamlit_app.py   # in a second terminal
```

**Docker (API only):** `docker compose up --build`, then open http://127.0.0.1:8000/docs. Ollama keeps running on your machine.

Tests, checks and evaluation commands: [docs/development.md](docs/development.md).

## API

| Endpoint | Description |
|----------|-------------|
| `POST /api/ask` | `{"question": "...", "conversation_id": "..."}` → `{"answer", "conversation_id", "steps", "forced"}`; send the returned `conversation_id` back to ask a follow-up, leave it out to start a new conversation; the logged-in customer goes in the `X-Customer` header (simulated login); 422 for invalid input, 503 if the LLM is unavailable |
| `GET /api/health` | liveness check (used by the Docker healthcheck) |
| `GET /api/eval/latest` | latest evaluation report that covers the served agent (`served_agent`): hit@k and accuracy / tool calls **per agent**; 404 if there is no report |

## Limitations

- **The login is simulated.** The customer comes from the `X-Customer` header, which a client can set freely. Production needs a verified token and a unique customer ID.
- **No rate limit**, and conversation memory is in RAM.
- **The small model makes mistakes:** it sometimes invents an answer that is not in the data, and does not always use the conversation history.

Attack tests and the full list: [docs/security.md](docs/security.md). Next steps: [ROADMAP.md](ROADMAP.md).

## Author

**Michał Litwin** · [LinkedIn](https://www.linkedin.com/in/mlitwin1/) · [GitHub](https://github.com/michallitwin)

Also see [PhishGuard Live](https://github.com/michallitwin/phishguard-live), a phishing-domain detector with FastAPI, Docker and CI.
