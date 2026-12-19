# policypiolt
A small, tested Python service that answers HR policy questions from a document set. It combines retrieval (BM25, LSA and a hybrid with re-ranking), an agent loop with tool/function calling, guardrails, tracing and an evaluation harness, behind a FastAPI REST API with a simple web UI.
# PolicyPilot: RAG + tool-calling assistant for HR policy questions

A small, tested Python service that answers HR policy questions from a document set. It combines retrieval
(BM25, LSA and a hybrid with re-ranking), an agent loop with tool/function calling, guardrails, tracing and an
evaluation harness, behind a FastAPI REST API with a simple web UI.

> **All documents and employee data are simulated** (fictional company, made-up policies and leave records).
> The default LLM is a deterministic offline stand-in (`MockLLM`) so everything runs and tests without an API key.

## Architecture

```
question -> guardrails (injection check) -> agent loop -> LLM adapter (mock | anthropic)
                                              |  tool calls (validated with pydantic)
                                              |    search_documents -> hybrid retriever (BM25 + LSA, RRF, re-rank)
                                              |    get_leave_balance -> employee CSV
                                              v
                          structured JSON answer {answer, citations}
                          -> validated (citations must come from retrieved chunks)
                          -> PII redaction -> response + JSONL trace
                          on any failure: degraded fallback = best retrieved passage
```

| Area | What is implemented |
|---|---|
| Retrieval | Sentence chunking with overlap; BM25; LSA (TF-IDF + SVD) embeddings; reciprocal rank fusion; query-term re-ranker; optional neural embeddings (`EMBEDDINGS=st`) |
| Agent | Tool/function calling loop with step limit, argument validation, structured output validation, one format retry, citation check, fallback |
| Guardrails | Prompt-injection screening, PII redaction (email, phone, Aadhaar-like, PAN) in answers and traces |
| Observability | One JSON trace per request: latency, tool calls, chunk ids, token and cost estimates, degraded/blocked flags |
| API | FastAPI: `POST /ask`, `GET /search`, `GET /chunk/{id}`, `GET /traces`, `GET /health`, UI at `/` |
| Quality | 18 pytest tests; evaluation script for retrieval and agent behaviour |

## Evaluation results

28 questions written to paraphrase the documents (for example "vacation days" instead of "annual leave").
Run with `python -m eval.run_eval`; raw output is in `eval/results.json`.

| Retrieval mode | Hit@1 | Hit@3 | MRR |
|---|---|---|---|
| BM25 | 64.3% | 89.3% | 0.778 |
| LSA | 67.9% | 89.3% | 0.793 |
| Hybrid (RRF + re-rank) | 64.3% | 89.3% | 0.771 |

Agent with the mock LLM: citation points to the expected document for **78.6%** of questions, the leave-balance
tool is chosen correctly for **100%**, and no request needed the degraded fallback.

**Reading the results:** the three modes score about the same on this small set, so the hybrid adds nothing here.
Misses are paraphrases with no shared vocabulary, such as "vacation" for "annual leave" or "doctor's note" for
"medical certificate". These are the cases neural embeddings should help with: run with `EMBEDDINGS=st` and compare.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                 # 18 tests
python -m eval.run_eval             # retrieval + agent evaluation
uvicorn app.main:app --reload       # open http://localhost:8000
```

```bash
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
     -d '{"question": "How many annual leave days does E1002 have remaining?"}'
```

Response (shape): `{"answer": "...", "citations": ["leave_policy#0"], "degraded": false, "blocked": false, "trace_id": "...", "tools_used": ["search_documents", "get_leave_balance"]}`

## Using a real LLM

```bash
export LLM_PROVIDER=anthropic
export ANTHROPIC_API_KEY=your-key
export ANTHROPIC_MODEL=claude-sonnet-4-6    # optional
uvicorn app.main:app
```

`AnthropicLLM` (in `app/llm.py`) calls the Messages API with tool use. It was written against the public API but
**has not been run against the live service in the build environment**, so test it with your key before relying on it.
Adding another provider means implementing one `chat(system, messages, tools)` method.

## Project layout

```
app/        chunking, retrieval, tools, llm, agent, guardrails, tracing, FastAPI app
data/       14 simulated policy documents, employees.csv, eval_set.json
eval/       run_eval.py and results.json
tests/      pytest suite (retrieval, tools, guardrails, agent failure modes, API)
static/     single-page UI
Dockerfile, .github/workflows/ci.yml
```

## Limitations

- Documents, employees and the 28-question evaluation set are simulated and were written by the project author, so
  the scores are indicative, not a benchmark.
- The mock LLM answers extractively; answer quality with a real model is not measured here.
- The offline LSA index cannot bridge paraphrases with no shared words (see results).
- The UI is plain HTML and JavaScript, not a React or TypeScript application.
- The `Dockerfile` and GitHub Actions workflow are included but were not executed in the build environment.
- No authentication, rate limiting or persistent store: it is a demo service, not production-ready.

## Next steps

React/TypeScript front end with streaming; neural embeddings and a re-ranking model; LLM-as-judge answer
evaluation; MCP-style tool servers; deployment with Docker and CI.
