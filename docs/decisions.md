# Design decisions and lessons

[← README](../README.md)

## How the two agents work

Both agents share the same tools in `src/agent/tools.py`. They differ in how the loop is run.

**ReAct loop** (`src/agent/react.py`): the LLM returns JSON, the code parses it, runs the tool and adds the result to the history. Each tool is allowed once; after `max_steps` the code forces a final answer.

**LangGraph** (`src/agent/graph.py`): the same loop expressed as a graph.

```
START -> agent --(tool call?)--> tools --+
           ^         | no                |
           |         v                   |
           |        END                  |
           +-----------------------------+
```

- `agent`: the LLM with tools bound through native tool calling (`bind_tools`); it either answers or asks for a tool.
- `tools`: `ToolNode` runs the requested tool and adds the result to the state (the message list).
- `tools_condition` routes to `tools` or ends the run; `recursion_limit` stops a loop that never ends and the customer gets a fallback message instead of an error.
- A checkpointer with a `thread_id` stores each conversation, so follow-up questions such as "Can I return it?" work in the API and the demo. The thread is tied to the logged-in customer, so knowing a conversation ID does not open someone else's conversation. The evaluation asks every question without memory.

## Design decisions

| Decision | Alternative | Why |
|----------|-------------|-----|
| Chroma for documents, SQLite for orders | one vector DB | documents are searched by meaning, orders by exact ID |
| Hand-written loop first, then LangGraph | LangGraph from day one | understand the mechanism, then compare on the same test set |
| Return and delivery decisions in code (`return_status`, `delivery_status`) | LLM compares numbers with the policy | the model said "yes" for a 38-day-old order with a 30-day window. **Code decides, the LLM explains.** |
| Decision sentences start with the verdict ("Return NOT possible: ...") | negation in the middle | the small model missed the negation |
| Similarity threshold for retrieved chunks | always pass top-k | weakly related paragraphs led to invented answers |
| Tool description asks for short policy topics | free-form queries | "returning a USB-C charger" scored 0.30, "returns" scores above the 0.35 threshold |
| Step limit with a fallback answer | stronger prompt only | a stricter prompt did not stop the loop; a rule in code always works |
| Native tool calling in LangGraph | JSON in the prompt | no JSON to parse; 0% forced answers in the evaluation (the graph has no one-call-per-tool rule) |
| Frozen date (`TODAY`) for evaluation | real date | reproducible results |
| Read-only SQL connection + `?` parameters | regular connection | no writes, no SQL injection |

Smaller choices: prompts live in `config/prompts/`, settings come from environment variables, chunks are indexed with stable IDs (`upsert`), the Docker image uses CPU-only PyTorch and has the model and index built in, and the uv version is pinned in Docker and CI.

## What didn't work

- **One-step router on mixed questions.** "Can I still return order 1042?" got a confident answer from the policy alone, without checking the order. Fixed by the agent loop.
- **Prompt rules for number comparison.** Three prompt versions did not stop wrong answers about the return window (0/3). A ready-made sentence in the tool result fixed it: for a small model, the form of the data matters more than instructions.
- **The loop did not stop.** The model kept repeating tool calls until the step limit. A prompt rule did not help; a forced answer in code did.
- **Example bias.** The model copied values from tool examples in the prompt (`get_order(1042)` for another customer). Fixed with placeholders.
- **Product names in policy queries.** In a follow-up ("Can I return it?") the model searched for "returning a USB-C charger", which scored 0.30 against the Returns section (0.72 for "Can I return a product?"). Lowering the threshold was risky because an unrelated chunk also scores 0.30. Fixed by asking for short policy topics in the tool description; the model now searches for "returns".
- **Invented return decision for orders in transit.** For a shipped order, `get_order` returned no `return_status`, so the model invented "you won't be able to return it". Fixed by computing a status for every order (issue #2).
- **A prompt fix that caused a regression.** A rule telling the model to call both tools for order + policy questions did not fix the warranty question and broke a return question that had passed. Reverted after the full evaluation showed it.
- **Memory is stored, but not always used.** In "What is the status of order 1043?" → "And when was it ordered?", the agent resolves "it" to order 1043 but searches the policy instead of reading `order_date` from the earlier tool result. Not fixed yet.
- **Cancelled orders got the wrong return status.** `return_status` only checked the delivery date, so a cancelled order (no delivery date) got "Not delivered yet: return possible within 30 days after delivery", and the agent could promise a return. The keyword grader marked these answers as correct; the bug was found by reading the answers. Fixed with a check for cancelled orders before the date logic, plus a regression test.
- **A prompt rule for "I don't know" made the agent refuse too often.** On both evaluation sets the agents answered unanswerable questions with an invented "no" or listed other options, because the search returns a related section (e.g. Payments for "installments"). A rule saying "a related section is not an answer; say I don't have this information" fixed 1 golden-set question and broke 4: ReAct refused an answerable policy question, and both agents stopped asking for an order number. LangGraph went from 90% to 84%. Reverted. With a small model, prompt rules trade one failure for another; the next step is a check in code or a stronger model. The run is kept in `data/eval/results/experiments/`.
- **Customer-facing tool messages broke the ReAct loop.** The LangGraph demo once told a customer "the customer needs to check their order number", copied from the tool error "Ask the customer to check the order number". Rewriting the two errors as sentences for the customer ("Please check your order number") broke one ReAct question (E03: "I don't know" instead of asking for the number) and changed nothing else. The old sentence works as an instruction for the loop, so it was reverted. Compared on the same machine: the first comparison mixed the change with a new laptop, which alone moved LangGraph from 90% to 94% (M02 now passes).
- **Fine-tuning for "I don't know" answers was not worth it.** Before planning it, I calculated an upper bound from the latest reports: if a perfect answerability gate fixed every `no_answer` failure and broke nothing, LangGraph would go from 28/31 to 29/31 on golden and from 10/12 to 11/12 on held-out, and ReAct from 29/31 to 30/31 and from 8/12 to 9/12. Adversarial has no such questions. That is at most one question per set, within the ±1 question runtime noise, so I decided not to fine-tune. Unanswerable questions stay on the roadmap as a check in code.
- **A local LLM judge did not beat keyword matching.** With store data, Qwen 2.5 7B agreed with human labels 87.2% of the time, the keyword grader 89.5%. A judge is only as good as the model behind it; it has to be validated against human labels before it replaces anything. See [LLM judge](evaluation.md#llm-judge).
- **A too broad `except` hid a bug.** After the ownership fix, `run_tool` called `get_order` without the customer. The `TypeError` was caught by an `except (KeyError, ValueError, TypeError)` meant for bad order numbers, so the agent asked customers for an order number they had already given. Nothing crashed; a test on `run_tool` found it.
- **The API read the wrong report.** `/api/eval/latest` took the last JSON file by name, and `adversarial_*.json` sorts after the date-named reports, so the endpoint crashed and the demo showed "API not reachable". It appeared only after a second report type was added. Fixed by reading date-named reports only, plus a regression test with both file types.
