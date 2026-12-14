# RegRAG

**An agentic, evaluated RAG assistant for pharma GxP and regulatory knowledge.**
Hybrid retrieval, a LangGraph agent that checks its own work and refuses to guess, a tool-calling
agent that combines documents with a structured CAPA register, an **MCP server** so Claude Desktop or
any MCP client can use it, PII guardrails, an audit log for every answer, and an evaluation suite
that runs as a quality gate in CI. It runs fully
offline out of the box and switches to **AWS Bedrock**, **Azure OpenAI**, **OpenAI** or **Google Gemini**
with one environment variable.

![ci](https://github.com/osama-fattah/regrag/actions/workflows/ci.yml/badge.svg)

**[Try the live demo →](https://regrag-demo.streamlit.app)** (offline mode, no sign-up)

## Why this exists

In regulated industries a wrong answer with confidence is worse than no answer. An assistant that
answers questions about SOPs, pharmacovigilance timelines or data-integrity rules must:

1. **Cite** the exact document and section behind every sentence.
2. **Abstain** when the approved documents don't answer the question, instead of improvising.
3. **Leave a trail**: who asked what, what was retrieved, what was cited, which model answered.
4. **Prove its quality** with metrics that are re-run on every change, not a demo that worked once.

RegRAG is built around those four requirements. They line up with the record-keeping, transparency
and human-oversight themes of the EU AI Act and with GxP expectations for validated systems.

## How it works

```mermaid
flowchart LR
    Q[Question] --> G[Guardrails<br/>PII redaction<br/>injection flag]
    G --> R[Retrieve<br/>BM25 + dense<br/>RRF fusion]
    R --> GR{Grade<br/>relevant?}
    GR -- no, retries left --> RW[Rewrite query] --> R
    GR -- no --> AB[Abstain]
    GR -- yes --> GEN[Generate<br/>cited answer]
    GEN -- not in sources --> AB
    GEN --> V{Verify<br/>grounded?}
    V -- no --> AB
    V -- yes --> A[Answer + citations]
    A --> L[(Audit log)]
    AB --> L
```

| Component | What it does | File |
| --- | --- | --- |
| Ingestion | Markdown / text / PDF, section-aware chunking with overlap; titles and headings indexed with the body | `ingest.py` |
| Hybrid retrieval | BM25 for exact terms ("ICSR", "Type II") + dense embeddings for paraphrase, fused with Reciprocal Rank Fusion | `index.py` |
| Agent | LangGraph state machine: retrieve → grade → (rewrite) → generate → verify → answer or abstain | `graph.py` |
| Reasoning strategies | `LLMReasoner` (Bedrock Converse, Azure OpenAI, OpenAI, Gemini) or `HeuristicReasoner` (offline, extractive, IDF-weighted) behind one interface | `reasoners.py` |
| Guardrails | Redacts emails, phone numbers, patient IDs and dates of birth before anything is logged or sent to a model; flags prompt-injection patterns; retrieved text is fenced as data in prompts | `guardrails.py`, `prompts.py` |
| Audit log | One JSONL record per request: hashed user, redacted question, retrieved and cited chunks, model, embedder, grounded/abstained, tokens, latency | `audit.py` |
| Evaluation | Retrieval (hit@k, MRR, recall@k), answer (key-fact recall, citation precision, grounded rate), abstention accuracy, optional LLM-judge relevancy, CI quality gate | `eval/` |
| Tool-calling agent | Planner/executor loop with native tool calling (OpenAI, Azure OpenAI, Bedrock Converse, Gemini) over SOP search, cited answers and a CAPA register; validated JSON output with one repair attempt; offline deterministic planner for CI | `agent.py`, `tools.py`, `llm.py` |
| MCP server | The same read-only tools plus a `regrag://documents/{doc_id}` resource, over stdio | `mcp_server.py` |
| Serving | Streamlit demo UI, FastAPI (`/ask`, `/health`), Docker image with a non-root user, GitHub Actions CI with a container smoke test | `api.py`, `Dockerfile` |

## Quickstart

```bash
pip install -e ".[dev]"
regrag ingest                      # index data/sample_corpus (offline embeddings)
regrag ask "How many days do we have to submit a serious ICSR?"
regrag eval --gate                 # run the gold set; fails if quality regresses
regrag eval-retrieval              # ablation: BM25 vs dense vs hybrid, no LLM needed
regrag serve                       # http://127.0.0.1:8000/docs
streamlit run streamlit_app.py     # the demo UI (pip install streamlit)
```

```text
$ regrag ask "Which GAMP category applies to custom bespoke software?"
Systems are classified using GAMP software categories. [1] Category 5 covers custom or bespoke
applications and requires the most rigorous lifecycle controls, including code review. [1]
  [1] IT-007 Computerised System Validation > Software categories (it-007-computerised-system-validation#002)

$ regrag ask "What is the company's parental leave policy?"
I can't answer that from the approved documents. Please check with the document owner or Quality Assurance.
```

### Use a real model

```bash
cp .env.example .env
# AWS Bedrock
export REGRAG_LLM=bedrock REGRAG_LLM_MODEL=anthropic.claude-3-5-haiku-20241022-v1:0
export REGRAG_EMBEDDINGS=bedrock REGRAG_EMBED_MODEL=amazon.titan-embed-text-v2:0 AWS_REGION=eu-west-1
# or Azure OpenAI
export REGRAG_LLM=azure REGRAG_LLM_MODEL=<deployment> REGRAG_EMBEDDINGS=azure REGRAG_EMBED_MODEL=<deployment>
pip install -e ".[bedrock,openai]"
regrag ingest && regrag eval
```

### Free option: Google Gemini

Gemini's free tier runs the full pipeline and agent through the native `google-genai` SDK, which
accepts Google's new `AQ.` auth keys (the OpenAI-compatible endpoint rejects them):

```bash
pip install -e ".[gemini]"
export GEMINI_API_KEY=<key from Google AI Studio>
export REGRAG_LLM=gemini              # model defaults to gemini-flash-latest
export REGRAG_MAX_RPM=8               # stay under the free-tier rate limit
regrag eval
```

Gemini embeddings are available too (`REGRAG_EMBEDDINGS=gemini`, then re-run `regrag ingest`). The
provider is tested against Google's real SDK with a mocked HTTP transport, so request payloads and
response parsing are checked in CI without a key.

Any other OpenAI-compatible endpoint (e.g. GitHub Models) works with `REGRAG_LLM=openai` and
`OPENAI_BASE_URL`.

Point `regrag ingest --src` at any folder of PDFs (for example public EMA or ICH guidelines) to use
your own corpus, and add questions to `data/eval/gold.jsonl`.

## Tool-calling agent

Some questions need records, not documents: *"Which critical CAPAs are overdue, and what must happen
within 24 hours of a critical deviation?"* The agent plans which tools to call, runs them, and answers
from their results only.

```text
$ regrag agent "Which critical CAPAs are overdue, and what must happen within 24 hours of a critical deviation?"
2 CAPAs match. CAPA-2026-003 (Enable audit trail on legacy HPLC data system; critical, QA-020) is in
effectiveness check, due 2026-07-19 (OVERDUE). CAPA-2026-007 (Temperature excursion during transport to
Belfast depot; critical, GDP-003) is open, due 2026-08-17 (OVERDUE). Critical deviations must be escalated
to the Qualified Person and the Head of Quality within 24 hours. [1]
  tools: query_capa_register({"classification": "critical", "overdue_as_of": "2026-11-12"}) -> ask_sops(...)
  sources: CAPA-2026-003, CAPA-2026-007, qa-014-deviation-capa#003
```

| Tool | What it does |
| --- | --- |
| `search_sops` | Hybrid search; returns passages with document, section and chunk id |
| `ask_sops` | The full grounded pipeline: cited answer or abstention |
| `query_capa_register` | Filters CAPA records by id, deviation, status, classification, procedure, or overdue date |
| `list_documents` | Lists the approved documents |

Guardrails specific to the agent:

- **No answers from model memory.** If the model answers without calling a tool, the agent refuses.
- **Sources must be real.** Every source in the final JSON must have appeared in a tool result;
  anything else is dropped and recorded in `dropped_sources` and the audit log.
- **Structured output.** The final answer is validated against a Pydantic schema, with one repair
  round if the model returns invalid JSON.
- **Tool errors are data.** Bad arguments come back to the model as an error message so it can retry,
  instead of crashing the loop. All tools are read-only.

Tool selection and citations are measured on their own gold set; see [Agent evaluation](#agent-evaluation).

## MCP server

Expose the same tools to Claude Desktop, Cursor or any MCP client:

```bash
regrag ingest                     # build the index once
regrag mcp                        # stdio MCP server
```

Claude Desktop (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "regrag": {
      "command": "regrag",
      "args": ["mcp"],
      "env": {
        "REGRAG_INDEX_DIR": "/absolute/path/to/regrag/.index",
        "REGRAG_CAPA_REGISTER": "/absolute/path/to/regrag/data/registers/capa_register.csv"
      }
    }
  }
}
```

Tools are annotated read-only and non-destructive. Each document is also available as a resource at
`regrag://documents/{doc_id}`.

## LoRA fine-tuned reranker

A cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) re-orders the hybrid retriever's
top 20 candidates. `regrag finetune` adapts it to the SOP corpus with **LoRA**: only low-rank
adapters on the attention query/value projections and the scoring head are trained, the base
model stays frozen, and it trains on a laptop CPU in minutes.

1. **Synthetic queries.** For each passage an LLM (`--queries llm`, e.g. Gemini) writes questions
   the passage answers, in its own words. Any query too similar to either evaluation set (token
   Jaccard >= 0.5) is dropped, so evaluation questions never leak into training.
2. **Hard negatives.** Other passages the hybrid retriever ranks highly for the same query.
3. **Training.** Binary cross-entropy on (query, passage) pairs; the adapter (a few hundred KB)
   is saved to `models/reranker-lora`.
4. **Evaluation.** Passage-level retrieval: is the exact passage containing the answer ranked
   first? Measured on the gold set and on a held-out **paraphrase set** of 22 questions written
   in everyday wording ("field rep", "lorry", "faking lab data") that does not match SOP
   vocabulary, which is where hybrid retrieval struggles (passage hit@1 0.59, MRR 0.69).

```bash
pip install -e ".[finetune,gemini]"
regrag finetune --queries llm      # trains, then compares no reranker / pretrained / LoRA
export REGRAG_RERANKER=models/reranker-lora
regrag ask "Vials were found frozen in the van - can they still be used?"
```

The comparison is written to `reports/rerank_report.md`. CI exercises the training, saving and
loading path on a tiny randomly initialised model.

**Results** (laptop CPU; 71 Gemini-generated training queries, 1 dropped for eval overlap; LoRA
r=8 on 74k of 22.8M parameters, 3 epochs, 94 s):

| Retriever | Gold set hit@1 / MRR | Paraphrase set hit@1 / MRR |
| --- | --- | --- |
| Hybrid BM25 + dense (no reranker) | 1.00 / 1.00 | 0.59 / 0.69 |
| + pretrained cross-encoder | 1.00 / 1.00 | **0.77 / 0.83** |
| + LoRA fine-tuned cross-encoder | 1.00 / 1.00 | 0.77 / 0.83 |

**Reading it honestly.** Reranking is the big win: on questions phrased in everyday language it
moves the right passage to first place 77% of the time instead of 59%, without hurting the gold set.
LoRA fine-tuning trained cleanly (loss 1.07 → 0.49) but matched rather than beat the pretrained
model: 71 synthetic queries over 8 documents is too little signal to improve on a model trained on
MS MARCO's ~500k queries. I didn't tune hyperparameters against the 22 test questions, since that
would only overfit the test set. A larger corpus, more queries per passage and a validation split
carved from the synthetic data are the next steps.

## Deploy to AWS (Terraform)

`infra/terraform` deploys RegRAG as a container on **AWS Lambda** behind a **function URL**, sized
for the free tier:

| Piece | Choice |
| --- | --- |
| Compute | Lambda container image (1 GB), FastAPI run unchanged via the AWS Lambda Web Adapter |
| Endpoint | Function URL with `RESPONSE_STREAM`, so `POST /ask/stream` streams server-sent events; IAM auth by default (`public_url = true` only for demos) |
| Model access | Least-privilege IAM: `bedrock:InvokeModel*` only when `llm_provider = "bedrock"`; Gemini key passed as a sensitive variable otherwise |
| Images | ECR with scan-on-push and a keep-last-5 lifecycle rule |
| Observability | Audit records written to stdout as JSON into a CloudWatch log group (14-day retention) |
| Cost guardrail | Optional monthly budget with an email alert at 80% forecast |

```bash
cp infra/terraform/terraform.tfvars.example infra/terraform/terraform.tfvars   # edit
scripts/deploy.sh          # creates ECR, builds + pushes the image, applies the rest
curl -X POST "$(terraform -chdir=infra/terraform output -raw function_url)ask/stream" \
     -H 'content-type: application/json' -d '{"question":"How long must GxP records be retained?"}'
```

CI runs `terraform fmt`, `terraform validate` and builds the Lambda image on every push.

### Streaming

`POST /ask/stream` returns `text/event-stream`: a `step` event after each agent node (retrieve,
grade, rewrite, generate, verify) and a final `answer` event with citations, so a UI can show
progress instead of waiting on the full pipeline.

## Evaluation

Gold set: 25 answerable questions across 8 SOPs and policies, plus 3 out-of-scope questions the system
must refuse. Each question lists its source document(s) and the key facts a correct answer must state.

Results on the same gold set, offline and on a real model:

| Metric | Offline baseline | Gemini (flash-lite) | What it means |
| --- | --- | --- | --- |
| hit@3 / MRR | 1.00 / 1.00 | 1.00 / 1.00 | Correct SOP retrieved first for every question |
| Key-fact recall | 0.88 | **0.96** | Answer states the required fact (e.g. "15 calendar days") |
| Citation precision | 1.00 | 1.00 | Every cited source is the correct document |
| Grounded rate | 1.00 | 1.00 | Every answer passed the verifier |
| Abstention accuracy | 1.00 | 1.00 | All out-of-scope questions refused |
| Answer rate | 0.96 | 0.96 | Answerable questions not refused |
| Answer relevancy (LLM judge) | n/a | 0.96 | How directly the answer addresses the question |

The offline baseline (`heuristic-extractive` + `hashing-2048` embeddings) runs in CI on every push. The
Gemini run used `gemini-flash-lite-latest` on the free tier with the same offline retrieval. Its mean
latency of ~23 s per question is almost entirely the free-tier throttle (8 requests/minute, 3–4
calls per question), not model time.

**What the model fixed, and what it didn't.** The offline mode's misses were vocabulary gaps ("sales
rep" vs "sales representative", "pass mark" vs "score required to pass"); Gemini answered all of them.
Gemini's one miss was a false refusal: for *"Within what time must critical deviations be escalated
to the Qualified Person?"* it retrieved the right passage and drafted an answer, but its own verifier
flagged the draft as unsupported, so the pipeline abstained. That is the intended failure direction
for a GxP assistant (refuse rather than risk a wrong deadline), and rejected drafts and the claims the
verifier objected to are now written to the audit log for review.

CI fails the build if hit@3 < 0.9, key-fact recall < 0.7 or abstention accuracy < 0.66. The gate earned
its place during development: the first version of the offline grader answered 2 of 3 out-of-scope
questions because generic words like "company" and "policy" counted as matches. IDF weighting and
light stemming fixed it; the unit tests now pin that behaviour. The real-model run also caught an
evaluation bug: on Windows the gold file was read in the local code page, so "2 °C to 8 °C" never
matched. Files are now read as UTF-8 and facts are matched after Unicode normalisation.

On an 8-document corpus retrieval is near-trivial, so treat these as regression baselines, not a benchmark.

### Retrieval ablation

Is hybrid retrieval worth it? `regrag eval-retrieval` runs both question sets through BM25 alone,
dense alone and the RRF-fused hybrid, with no LLM in the loop, and writes
`reports/retrieval_ablation.md`. "Passage" metrics ask whether the exact chunk containing every key
fact is ranked first, which is stricter than finding the right document.

Offline run (`hashing-2048` embeddings, 51 chunks, top 10 per query, under 1 s):

| Retriever | Gold doc hit@1 | Gold passage hit@1 / MRR | Paraphrase passage hit@1 / MRR |
| --- | --- | --- | --- |
| BM25 only | 1.00 | 0.96 / 0.98 | 0.59 / **0.71** |
| Dense only | 0.96 | 0.96 / 0.98 | 0.55 / 0.62 |
| **Hybrid RRF (k=60, default)** | **1.00** | **1.00 / 1.00** | 0.59 / 0.69 |
| Hybrid RRF (k=1) | 1.00 | 1.00 / 1.00 | 0.59 / 0.67 |
| Hybrid RRF (k=120) | 1.00 | 1.00 / 1.00 | 0.59 / 0.69 |

**What it shows.** On questions in SOP vocabulary each retriever misses one passage the other finds,
and fusion gets all 25. On everyday paraphrases, though, BM25 alone ranks slightly better than the
hybrid (MRR 0.71 vs 0.69): the offline "dense" retriever is a feature-hashing embedder, so it has no
real notion of meaning and mostly adds noise there. Paraphrase is exactly the gap a semantic
embedder (Titan, `text-embedding-3`, Gemini) or the cross-encoder reranker above is meant to close;
re-run the command after `REGRAG_EMBEDDINGS=bedrock regrag ingest` to measure that. The RRF constant
barely matters at this corpus size; small k over-trusts whichever list ranks a passage first.

### Agent evaluation

The tool-calling agent has its own gold set (`data/eval/agent_gold.jsonl`): 20 questions that need the
CAPA register, the SOPs, or both, including 3 it must refuse (two out of scope, one about a CAPA id that
doesn't exist). Each item lists the tool groups the question needs (`register`, `sops`: either
`ask_sops` or `search_sops` counts) and the CAPA ids or documents a correct answer must cite. Overdue
answers depend on the date, so the run is pinned to the date the set was written (`--as-of`).

```bash
regrag eval-agent            # writes reports/agent_eval_report.md; --gate fails CI on regressions
```

| Metric | Offline planner, first run | After planner fixes | What it means |
| --- | --- | --- | --- |
| Tool-selection accuracy | 0.85 | **1.00** | Used exactly the tool groups the question needs |
| Source recall | 0.895 | **0.971** | Expected CAPAs / documents that were cited |
| Source precision | 0.945 | **1.00** | Cited sources that were expected |
| Key-fact recall | 0.80 | **1.00** | Answer states the required fact |
| Abstention accuracy | 1.00 | 1.00 | Refused all 3 unanswerable questions |

The first run found three planner bugs: a two-part question (*"CAPA-2026-007 is a temperature
excursion. What happens to a biologic product that was frozen below 0 °C?"*) only queried the
register; *"Are any pharmacovigilance CAPAs overdue?"* ignored the topic and returned every overdue
CAPA; and list answers were cut at 5 records, so *"Which deviations are still open?"* cited 5 of 7.
The planner now checks each sentence for a policy question, maps topic words to the owning procedure,
and lists up to 10 records. The remaining miss is retrieval, not planning: the change-control
question is routed correctly but `ask_sops` abstains on it. These fixes were made against this set,
so the offline numbers are a regression baseline; the same command scores the LLM planner when a
provider is configured. CI gates on tool-selection accuracy ≥ 0.9, source recall ≥ 0.8 and
abstention accuracy = 1.0.

## Design decisions

- **Abstain over improvise.** Three independent exits lead to a refusal: nothing relevant retrieved
  (after one query rewrite), the model says the sources don't contain the answer, or the verifier finds
  an unsupported claim. In a GxP setting a refusal is a safe failure; a fabricated deadline is not.
- **Hybrid retrieval.** Regulatory text is full of exact identifiers (EudraVigilance, Type II, GAMP
  Category 5) that dense embeddings blur; BM25 catches them, dense retrieval catches paraphrase. RRF
  needs no score calibration between the two. The
  [retrieval ablation](#retrieval-ablation) measures the trade-off instead of assuming it.
- **Strategy interface for reasoning.** The agent graph doesn't know whether a step is answered by
  Claude on Bedrock or by a deterministic heuristic. That keeps CI free, fast and reproducible, and
  makes model swaps a configuration change.
- **Audit by default.** Questions are redacted before logging, users are hashed, and each record links
  the answer to the exact chunks and model version used, which is what an auditor or incident
  investigation needs.

## Roadmap

- Cross-encoder re-ranking (Bedrock Rerank / Cohere) and a re-ranking ablation in the eval report
- pgvector backend for multi-tenant deployment
- LangSmith / OpenTelemetry tracing and a RAGAs comparison run
- Agent evaluation run on a real model (Gemini / Bedrock) alongside the offline planner
- Terraform module for ECS Fargate + Bedrock with private VPC endpoints

## Project layout

```
src/regrag/         library, agent, API and CLI
data/sample_corpus/ 8 synthetic SOPs for a fictional company (no real or confidential content)
data/registers/     synthetic CAPA register (CSV) used by the agent and MCP server
data/eval/          gold question sets (RAG answers, hard retrieval, agent)
tests/              unit, pipeline, agent, MCP, Gemini, API, fine-tuning and evaluation-gate tests
reports/            latest RAG and agent evaluation reports
```

The sample corpus describes a fictional company and was written for this project. Regulatory figures
in it (for example ICSR timelines) follow public EU guidance but are simplified; don't rely on them for
compliance decisions.

## License

MIT
