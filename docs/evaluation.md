# Evaluation

[← README](../README.md)

## Summary

Golden set of 31 questions, `llama3.2` running locally, frozen date for reproducible answers:

| | One-step baseline | ReAct loop | LangGraph |
|---|---|---|---|
| **Correct answers** | 28/31 (90%) | **29/31 (94%)** | 28/31 (90%) |
| Tool calls per question | 1.0 | 1.13 | **1.0** |
| Forced answers (repeated tool or step limit) | – | 26% | **0%** |
| Retrieval hit@2 | 100% | 100% | 100% |
| **Held-out set (12 new questions), keyword grader** | – | 8/12 (67%) | **10/12 (83%)** |
| **Held-out set, human labels** | – | 6/12 (50%) | **10/12 (83%)** |

> The golden-set columns are from the Windows machine used at the time. On a MacBook both agents score 29/31 (94%) in the same run (`experiments/20261121_1355_mac_baseline.json`), and LangGraph repeated 29/31 in the latest report (2026-12-20). The README shows the MacBook numbers.

On the golden set the agents were tuned on, ReAct looks best. On 12 new questions it drops to 67%, and to 50% by my hand labels (the keyword grader passed three wrong answers and failed a correct one), while LangGraph holds at 83%: the ReAct loop was more overfitted to the tuning set. See [Held-out set](#held-out-set).

In the latest run ReAct answered one more question (29 vs 28). The difference is a single question that changed between runs (see v6), so both agents are at the same level within ±1 question.
LangGraph never hit the step limit and made fewer tool calls; one likely reason is native tool calling, which replaces the JSON the loop has to parse.

The 26% forced answers in the ReAct loop come from the one-call-per-tool rule: the model asks for the same tool again, the code blocks it and forces an answer from the context it already has. All 8 forced answers in the latest run were still correct. LangGraph has no such rule (only a recursion limit), so part of the 26% vs 0% gap comes from this difference.

## Method

- **Golden set:** 31 questions in 5 categories (10 policy, 6 order, 8 mixed, 4 not in data, 3 missing info), each with expected facts (several accepted wordings), expected tools and, for policy questions, the expected section.
- **Correctness:** the answer must contain an accepted wording of every expected fact, matched as **whole words** (`no` does not match `know`).
- **Retrieval hit@k** is measured without the LLM, so a wrong answer can be traced to the retriever or to the model.
- Also measured: tool choice, tool calls per question, forced answers, latency. Each run saves every answer as JSON.
- Both agents run through the same harness; the LangGraph agent is wrapped in an adapter that returns the loop's output format, and runs without conversation memory so answers do not leak between questions.

## Current results

| Metric | Baseline | ReAct loop | LangGraph |
|---|---|---|---|
| Correct, overall | 90% | **94%** | 90% |
| Policy | 100% | 90% | **100%** |
| Order | 100% | 100% | 100% |
| Mixed | 88% | **100%** | 75% |
| Not in data | 100% | 75% | 75% |
| Missing info | 33% | **100%** | **100%** |
| Tool calls per question | 1.0 | 1.13 | **1.0** |
| Forced answers | – | 26% | **0%** |

Latency is not compared: between runs a local Ollama update changed it from ~1.5 s to ~0.4 s per answer for LangGraph, so the numbers are not comparable. The baseline comes from an earlier run.

## Error analysis

| Agent | Question | Error type | Cause |
|---|---|---|---|
| LangGraph | "Is the smartwatch from order 1042 still under warranty?" | skipped second tool | answered from one tool, so "24 months" is missing |
| LangGraph | "Do you ship to Japan?" | hallucination from related context | the Delivery section passes the threshold and the model adds "Japan" |
| LangGraph | Return question for order 1041 (M02) | "I don't know" despite the data | the tool returned a clear verdict, but the model answered "I don't have this information"; appeared after the Ollama update |
| ReAct | "Do you have a store in Krakow?" | wrong "no" instead of "I don't know" | the policy says nothing about stores |
| ReAct | "Who pays for return shipping?" | incomplete answer | "unless the product is damaged" left out |

## Held-out set

The golden set was used to tune prompts and code for six versions, so its scores are optimistic. To measure that, I wrote 12 new questions in the same five categories **after** tuning (`data/eval/heldout_set.json`) and ran them once. Rule: the agents are **not** changed to fit these questions; if they were, the set would stop being held out.

| | ReAct loop | LangGraph |
|---|---|---|
| Golden set (tuned) | 94% (29/31) | 90% (28/31) |
| **Held-out, grader** | 67% (8/12) | **83% (10/12)** |
| **Held-out, human labels** | 50% (6/12) | **83% (10/12)** |
| Retrieval hit@2 | 100% | 100% |

The human labels are in `data/eval/judge_labels.json`. Answers the grader failed:

| Agent | Question | What it said | Error type |
|---|---|---|---|
| ReAct | H02 damaged headphones, who pays to send them back? | "Yes, you will have to pay" | skipped "unless the product is damaged" (same as P05 on the golden set) |
| ReAct | H03 what to attach to a complaint? | "the TechNova Online Store Policy" | misread the chunk; should be "proof of purchase" |
| ReAct | H09 is the speaker from 1044 still under warranty? | "24 months… would still be valid" | **correct answer, grading error** ("still be valid" does not match "still valid") |
| ReAct | H10 can I pay in installments? | "No, TechNova does not offer installment payment options" | invented "no" instead of "I don't know" |
| LangGraph | H09 warranty for 1044 | "still valid", no order lookup, no "24 months" | used one tool instead of two (same as M07 on the golden set) |
| LangGraph | H10 installments | listed the payment methods | answered next to the question instead of "I don't have this information" |

Wrong answers the grader passed, because they contain an expected word:

| Agent | Question | What it said | Error type |
|---|---|---|---|
| ReAct | H04 ordered at 3 PM, shipped the same day? | "orders placed before 2:00 PM are not guaranteed to ship the same day" | reverses the policy; matched "2:00 PM" |
| ReAct | H07 too late to send back the webcam from 1047? | "Yes, it is too late" | the window is still open; matched "yes" |
| ReAct | H12 package status, no order number | "No, …", then asks for the number | guessed a status first; matched "order number" |
| LangGraph | H12 package status, no order number | "Your package has not been shipped yet" | invented a status; matched "order number" |

> **Correction (January 2027):** this section used to give ReAct 9/12 (75%) "after reading the answers". That corrected the wrong failure in H09 but not the three wrong passes. The hand labels give 6/12.

What it shows:
- **ReAct was more overfitted** to the golden set (94% → 50% by human labels) than LangGraph (90% → 83%). Part of the loop's lead came from prompt fixes for specific questions.
- **Retrieval is not the problem here** (hit@2 = 100%); every error comes from the model. The policy is only 5 chunks, so this says little about retrieval on a larger knowledge base.
- **Two weaknesses repeat on both sets:** questions with no answer in the data (both agents invent or deflect instead of saying "I don't know") and order + policy questions (LangGraph calls one tool).
- With 12 questions, one answer is ~8 percentage points, so these numbers are a direction, not a precise score. The grading error in H09 was not "fixed" after seeing the answer; an [LLM judge](#llm-judge) was tried instead.

## LLM judge

The keyword grader checks words, not meaning (H09: "would still be valid" failed). I tested an LLM judge (`src/eval/judge.py`): a different, larger model than the agent (Qwen 2.5 7B vs Llama 3.2 3B) gets the store data, the question, the reference facts and the answer, writes a reason first and then a pass/fail verdict. Before trusting it, I labelled 86 answers by hand (golden + held-out, both agents, `data/eval/judge_labels.json`) and measured how often each grader agrees with me:

| | Agreement with human labels | False pass | False fail | Errors |
|---|---|---|---|---|
| Keyword grader | **89.5%** | 6 | 3 | **9** |
| LLM judge v1 (no store data) | 73.3% | 2 | 21 | 23 |
| LLM judge v2 (with store data) | 87.2% | 6 | 5 | 11 |

- **v1 failed correct answers** because it could not check them: an answer with a correct extra detail (a delivery date, a price) looked "invented".
- **Giving the judge the store data cut false fails from 21 to 5**, but it still did not beat the keyword grader and let as many wrong answers through (6 false passes).
- **The 7B judge misreads data and its own rules:** it passed "We do not have a store in Krakow" for a question the data cannot answer, and wrote "$99.90 is above $70, but the customer paid for delivery" in one reason.
- v2 was changed after seeing v1's mistakes on the same 86 labels, so 87% is optimistic. The prompt is not tuned further on these labels.

Decision: the keyword grader stays the main metric. The judge is kept as code: the model is a setting (`JUDGE_MODEL`), and with a Bedrock client it will be re-validated on the same labels with a stronger model (Claude on Amazon Bedrock). It replaces the grader only if it agrees with the human labels more often. Until then it is useful as a second opinion: answers where the grader and the judge disagree go to manual review.

## History of changes

| Version | Change | Baseline | ReAct | LangGraph |
|---|---|---|---|---|
| v1 | first run (substring grading) | 20/30 | 21/30 | – |
| v1b | **whole-word grading**, same answers re-graded | 18/30 | 20/30 | – |
| v2 | **similarity threshold** 0.35 in `search_policy` | 24/30 | 23/30 | – |
| v3 | **delivery decision in code**, **one call per tool**, edge case at exactly $70.00 | 22/31 | 24/31 | – |
| v4 | verdict-first `delivery_status`; grade the return verdict, accept more wordings | 28/31 | 29/31 | – |
| v5 | **LangGraph agent**; `return_status` for orders not delivered yet; short policy queries; one grading fix ("November 19th") | – | 29/31 | **29/31** |
| v6 | **cancelled orders**: `return_status` / `delivery_status` fixed, regression test | – | 29/31 | 28/31 |

- **v1 → v1b:** the first grader was too lenient. Fixing it lowered the scores but made them honest.
- **v2:** the threshold was chosen from measured scores (answerable questions ≥ 0.40, unanswerable ≤ 0.30) and cut invented answers.
- **v3:** one call per tool cut tool calls from 2.2 to 1.06 per question and latency from 8.1 s to 5.0 s. Added a 31st question to test the edge case of an order of exactly $70.00 (the free-delivery threshold).
- **v5:** the first LangGraph run scored 28/31, but one failure was a grading error ("November 19th" did not match "November 19"). A prompt rule meant to fix the warranty question broke a return question that had passed, so it was reverted.
- **v6:** cancelled orders now get correct statuses (O03, O06 answered correctly in both agents). LangGraph dropped from 29/31 to 28/31 on M02. `git diff` shows the code path for this order did not change, and the model and temperature (0) are the same, so the change most likely comes from the runtime (Ollama updated itself between runs).

## Limitations of the evaluation

- **The agents were tuned on the same 31 questions they are evaluated on**, so these scores are optimistic. The [held-out set](#held-out-set) measures the gap (ReAct 94% → 50% by human labels, LangGraph 90% → 83%), but it has only 12 questions.
- One question is ~3 percentage points; keyword grading checks facts, not tone or completeness.
- Results depend on the runtime: with the same model, code and temperature 0, one question changed after the local Ollama was updated, and LangGraph scores 90% on the Windows machine but 94% on a MacBook. Scores should be read as ±1 question, and a change is compared only against a baseline from the same machine. Every report now records its runtime (`run_at`, platform, CPU, Ollama version, model digest); inside Docker this describes the container, not the host. Reports from before 2026-12-20 do not have it.
- The golden set has single questions only; an automated test checks that memory is stored per conversation, but whether the real model uses it is tested by hand.
