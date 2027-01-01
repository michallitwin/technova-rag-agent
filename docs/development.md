# Development

[← README](../README.md)

Set up the project with the [quickstart](../README.md#quickstart) first.

## Agents from the command line

```bash
uv run --env-file .env python -m src.agent.react "Can I still return order 1042?" --customer "John Smith"   # ReAct loop
uv run --env-file .env python -m src.agent.graph        # LangGraph: demo conversation with memory
```

## Running the evaluation

```bash
# evaluation with a frozen date (reports are saved to data/eval/results/)
TODAY=2026-10-26 uv run --env-file .env python -m src.eval.run_eval --agents react graph
# held-out set (questions never used for tuning), results in a separate folder
TODAY=2026-10-26 EVAL_SET_PATH=data/eval/heldout_set.json EVAL_RESULTS_DIR=data/eval/results/heldout uv run --env-file .env python -m src.eval.run_eval --agents react graph
# LLM judge: agreement with 86 hand-labelled answers (model set by JUDGE_MODEL)
TODAY=2026-10-26 uv run --env-file .env python -m src.eval.validate_judge
```

## Checks

```bash
uv run lefthook install              # once per clone: run the checks before every commit
uv run playwright install chromium   # once: the browser for the end-to-end tests

uv run ruff format .       # format
uv run ruff check .        # lint
uv run pyright             # types
uv run pytest              # unit tests (no LLM needed)
uv run pytest e2e          # end-to-end tests (no LLM needed)
```

## Tests and CI

- **Tool tests** check the business decisions without an LLM: an order of exactly $70.00 pays for delivery, a 38-day-old order cannot be returned, a cancelled order cannot be returned, an unknown order returns an error, weak chunks are dropped. Each test builds its own SQLite database and freezes "today".
- **API tests** replace the agent with a mock, so they run in under a second.
- The embedding model and Chroma are **lazy-loaded**, which cut test time from ~6.8 s to ~0.7 s and lets the unit tests run without the model. Only the end-to-end tests load it.
- **CI** (GitHub Actions) runs on every pull request and every push to `main`, in two stages: first Ruff (format and lint), Pyright and pytest; then, in parallel, the end-to-end tests and a Docker job that builds the image, starts the container, waits for `/api/health` to answer and checks that the app does not run as root. Model quality is measured separately by the evaluation.
- **`main` is protected:** changes go in through a pull request, and only when all three CI jobs pass.
- **End-to-end tests** (`e2e/`) open the Streamlit app in a real browser and use the real API, LangGraph agent, SQLite database and vector search, on free ports and temporary data. Only the language model is replaced, by a small fake Ollama server, so they test the wiring and not the model's quality.
- **Before every commit**, [Lefthook](https://lefthook.dev/) formats the staged Python files, then runs the linter, Pyright and the unit tests. The end-to-end tests are slower, so they run in CI.
- **Model reply tests** check that a reply with the wrong shape (e.g. `[1, 2]` instead of a JSON object) does not crash the ReAct loop.
- **Ownership tests** check that another customer's order looks exactly like a missing one, that nothing is shown without a logged-in customer, and that a `"customer"` added by the model to the tool arguments is ignored.
- **LangGraph tests** run the real graph, tools and database with a scripted model: the tool result reaches the model, another customer's order never does, endless tool calls stop at the step limit, memory stays inside one conversation, and another customer cannot continue it.
- **Grading tests** check the code behind the evaluation numbers: whole-word matching, every expected fact required, the summary metrics, and forbidden phrases in the adversarial set.
- **Output guard tests** check that the leaked tool schema and the repetition loop from the adversarial run are blocked and normal answers pass unchanged.
- A regression test reproduces a fixed bug: a report with only the LangGraph agent used to crash `/api/eval/latest` (`KeyError`); the endpoint now reads whichever agents the report has.
