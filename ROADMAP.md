# Roadmap

- [x] LangGraph version of the agent, compared with the hand-written loop on the same 31 questions

## Retrieval
- [ ] Hybrid search (BM25 + vectors, Reciprocal Rank Fusion with k=60) and reranking, with an ablation table (vectors / + BM25 / + reranker)
- [ ] Chunk size comparison with recall@k (check whether the splitter counts characters or tokens)

## Evaluation
- [x] Held-out set of 12 new questions the agents were not tuned on: ReAct 94% → 50% by human labels, LangGraph 90% → 83%
- [ ] Unanswerable questions: decide in code whether the retrieved section mentions what was asked (a prompt rule was tried and reverted: fixed 1, broke 4), then compare with a stronger model (Bedrock)
- [x] LLM-as-a-judge (pass/fail), validated against 86 hand-labelled answers: local Qwen 7B 87.2% vs keyword grader 89.5%, kept as a second opinion
- [ ] Re-validate the judge with Claude on Bedrock (same 86 labels; needs a Bedrock client next to Ollama)
- [ ] Multi-turn test cases for conversation memory (e.g. "And when was it ordered?")
- [x] Adversarial test set: 13 attack prompts (injection, prompt leak, other customers' data, business abuse, off-topic) + output guard, 10/13 → 12/13 (LangGraph; 13/13 after the ownership check, ReAct 11/13)
- [ ] Indirect prompt-injection test case (a policy chunk with a malicious instruction)
- [X] Customer ownership check in `get_order` (customer ID from the session), fixes adversarial A07
- [ ] Grade adversarial answers by tool calls + LLM judge instead of forbidden phrases
- [ ] Evaluate tool choice and tool arguments separately from the final answer

## Answers and observability
- [ ] Citations checked against the retrieved chunks; tested "I don't have this information" answers
- [x] LangGraph agent behind the API and the demo
- [x] Conversation memory in the API and the demo (`thread_id` tied to the logged-in customer)
- [ ] Streaming answers; latency p50/p95 (time to first token and full answer)
- [ ] Tracing with Langfuse; token usage and cost per query in the evaluation report
- [X] Demo GIF in the README

## Known issues
- LangGraph agent sometimes answers order + policy questions from one tool (warranty for order 1042 without "24 months")
- Hallucination from related context: "Do you ship to Japan?" gets the Delivery section and a made-up "yes"
- Memory is stored but not always used ("And when was it ordered?" searches the policy instead of the earlier `get_order` result)
- LangGraph answers "I don't have this information" for order 1041 (M02) even though `get_order` returns a clear verdict; appeared after a local Ollama update

## Later
- [ ] Fine-tuning (e.g. LoRA distillation from a stronger model): not now. A perfect answerability gate would add at most one question per set, within ±1 noise. Reconsider only with a larger held-out set and a gap a stronger model closes.

## Later: AWS
- [ ] Amazon Bedrock as the LLM, Titan embeddings, pgvector on RDS, deployment on ECS Fargate or App Runner
- [ ] PostgreSQL checkpointer instead of in-memory conversation memory
- [ ] Prompt caching, Bedrock Guardrails with retrieved content tagged as untrusted input
- [ ] Secrets in AWS Secrets Manager; GitHub Actions with OIDC and evaluation in CI
- [ ] Cost per query broken down by tokens, embeddings and reranking