# AI HR Helpdesk & Workforce Assistant

An HR self-service platform for **ABC Corporation**: workforce allocation, leave
management and expense claims, plus an AI assistant that

- answers **policy questions** from 19 HR/finance documents with citations (Agentic RAG),
- answers **data questions** about the HR database in plain English (safe Text-to-SQL with row-level security),
- **does things**: applies for leave, submits expense claims, cancels or approves requests, always after the employee clicks *Approve*,
- remembers the conversation, streams its progress, and records latency, tokens and feedback for every answer.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full design and the reasons behind each choice.

## Architecture

```
frontend/  React 19 + TypeScript + Vite + Tailwind CSS + TanStack Query
   │  /api (Vite proxy in dev, nginx in Docker) · Server-Sent Events for the assistant
backend/   FastAPI + SQLAlchemy 2 + Pydantic + LangGraph
   app/
     api/routes/   HTTP layer (thin): workforce, hr, policy, chat
     services/     business rules: leave policy, expense workflow, allocations
     rag/          knowledge base: loaders, chunking, Chroma index, hybrid retriever, Agentic RAG graph
     assistant/    main LangGraph graph: router, SQL agent + SQL guard, HR actions, chat service
     schemas/      request/response models (Pydantic)
     db/           ORM models, session, reproducible seed data
     core/         settings (.env), domain errors
   data/           policies/ (19 docs, MD + PDF); generated: hr_helpdesk.db, vectorstore/, checkpoints.db
   eval/           retrieval eval (70 questions) + end-to-end assistant eval (45 cases)
   tests/          75 pytest tests, no API key needed (fake embeddings, scripted LLM)
legacy/    original Streamlit chatbot (v1/v2), kept as the baseline
```

Each request goes **route → service → ORM**. Every business rule lives in `services/`
(balance, 3-day advance notice, overlapping leave, sick-leave documents, expense status
changes), and the UI and the AI assistant call the same functions, so they enforce the
same rules. The Leave Policy limits live in `services/leave_rules.py` (consecutive-day
limits, unpaid leave per year, annual leave after 3 months). They are checked on apply and
approve, and listed by `GET /api/leave/violations`, the **Leave → Policy checks** tab and the
`LeavePolicyViolation` table the SQL agent reads.

### The assistant (Phase 3)

```
                      ┌─ policy ──► Agentic RAG (retrieve → grade → generate → verify) ─┐
                      ├─ data ────► Text-to-SQL agent (scoped, read-only, self-correcting) ┤
 message ─► route ────┼─ both ────► policy ‖ data in parallel ───────────────────────────┼─► compose ─► reply
  (1 LLM call;        ├─ action ──► prepare ─► ⏸ employee approves ─► execute ──────────┤
   greetings: none)   └─ smalltalk / off-topic (fixed reply, no LLM) ──────────────────────┘
```

- **Router**: one structured LLM call picks the route, rewrites follow-ups into a standalone question (memory), and writes the policy search queries, so the RAG graph skips its own planning call.
- **Text-to-SQL safety**: an LLM-written query passes 5 layers: static checks, a read-only connection, the SQLite authorizer (only `SELECT` on HR tables), **row-level security** (employees see only their own leave/expense rows, managers see their direct reports, HR sees everything), and a timeout plus row cap. A failed query is sent back to the LLM with the error, for one retry.
- **Human-in-the-loop**: actions are validated with the same service rules, shown as an approval card, and executed only after `interrupt()` is resumed with *Approve*. The acting employee always comes from the session, never from the model.
- **Memory**: LangGraph's SQLite checkpointer keeps each conversation's messages and any paused approval, so both survive restarts. The UI's chat history, feedback and analytics live in `ChatThread` / `ChatMessage`.
- **Cost controls**: default `gpt-5.4-nano` with low reasoning effort, an output cap, the router doubling as search planner, no LLM for greetings, off-topic or empty SQL results, and a 6-message history window. Every answer records its tokens and latency.

### RAG pipeline (Phase 2)

```
 policies/*.md|*.pdf ──► load (front matter / PDF info: doc_id, version, effective date, status)
                     ──► section-aware chunking + context header ("Leave Policy > 4.2 Sick Leave")
                     ──► embed ──► Chroma (persistent; only new/changed docs re-embedded)

 question ──► retrieve: vector top-20 + BM25 top-20 ──► RRF fusion ──► cross-encoder rerank ──► top 6
          ──► grade (LLM keeps relevant passages; not enough? rewrite queries and retry, max 2)
          ──► generate (answer only from passages, [n] citations)
          ──► verify (every claim supported? if not, regenerate once)
```

Superseded policies stay in the index for audit, but retrieval filters to `status=active`.
Embeddings are local `BAAI/bge-small-en-v1.5` (fastembed, free) or OpenAI `text-embedding-3-small`.
The reranker is FlashRank `ms-marco-MiniLM-L-12-v2` (ONNX; no GPU or torch).

## Evaluation (Phase 4)

**Retrieval** (`python -m eval.retrieval_eval`, 70 labelled questions, local embeddings, no LLM):

| Strategy | hit@1 | hit@3 | MRR@10 |
|---|---|---|---|
| Vector only (legacy approach) | 78.6% | 88.6% | 0.852 |
| BM25 only | 61.4% | 77.1% | 0.696 |
| Hybrid (RRF) | 72.9% | 85.7% | 0.801 |
| Vector + rerank (no BM25) | 78.6% | 91.4% | 0.849 |
| **Hybrid + rerank** | **78.6%** | **94.3%** | **0.860** |

**End-to-end assistant** (`python -m eval.assistant_eval`): 45 labelled cases covering
policy answers, "not in the policies", data questions, policy + data, multi-turn memory,
actions and adversarial prompts. Scoring is deterministic, so it adds no judge-model tokens:

- key-fact recall and citation hit
- groundedness and "not found" correctness
- **SQL execution accuracy**: the agent's result is compared with a gold query run under the same user's scope
- action correctness
- the database file unchanged after the run

| Command | What it does | LLM cost |
|---|---|---|
| `python -m eval.assistant_eval --check` | validates the labels (facts are in the docs, gold SQL runs) | none |
| `python -m eval.assistant_eval` | smoke subset, 12 cases | ~40 nano calls |
| `python -m eval.assistant_eval --all` | all 45 cases | ~150 nano calls |
| `python -m eval.assistant_eval --all --model gpt-5.4-mini` | model comparison | |

Latest live smoke run (`gpt-5.4-nano`, reasoning effort low): **12/12 cases passed**.
Routing, fact recall, citation hit, SQL execution accuracy, action accuracy and groundedness
were all 100%, and the database was unchanged. It used about 2,000 tokens per question,
with a median latency of 4.5 s (p95 8.4 s).

Results are saved to `eval/results/`. The **Dashboard** shows live usage: answers by route,
average and p95 latency, helpful rate from thumbs up/down, verified-answer rate, and tokens per answer.

**Tests:** `cd backend && pytest` runs 75 tests in about 10 s. They use no API key and no tokens:

- API tests
- RAG pipeline tests
- 23 SQL-safety tests: writes, PRAGMA and ATTACH, view bypass, runaway queries, scoping
- assistant graph tests: routing, parallel branches, interrupt and resume, memory
- SSE chat API tests
- eval scoring tests

## Run locally

**Requirements:** Python 3.12 and Node 20 or newer.

```bash
# 1. Backend
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt
cp .env.example .env                 # add OPENAI_API_KEY for answers (search + data pages work without it)
cd backend
python -m app.db.seed                # creates + seeds data/hr_helpdesk.db (use --reset to rebuild)
python -m app.rag.ingest             # builds the vector index (also done automatically on first use)
uvicorn app.main:app --reload --port 8000

# 2. Frontend (new terminal)
cd frontend
npm install
npm run dev                          # http://localhost:5173
```

Use the **"Acting as"** selector in the top bar to switch between HR, manager and
employee users. The assistant, approvals and data access all follow the selected user's role.

API docs: http://localhost:8000/docs

If port 8000 is busy (e.g. Unreal Editor uses it), run the API on another port and point the dev proxy at it:
`uvicorn app.main:app --reload --port 8001` and `API_TARGET=http://127.0.0.1:8001 npm run dev`.

### Docker

```bash
docker compose up --build            # http://localhost:8080
```

Two containers: the FastAPI backend (it seeds the database on first start) and nginx, which
serves the React build and proxies `/api`, with buffering off so the assistant's progress
events stream. The database, vector index, model cache and chat checkpoints persist in the
`hr-state` volume.

## Data model

| Table | Purpose |
|---|---|
| `Employee` | Directory, plus `manager_id`, `access_role` (employee/manager/hr) and `employment_type` |
| `Role`, `Shift`, `Stream` | Org setup |
| `EmployeeAllocation` | Role/shift/stream history (`end_date IS NULL` = current) |
| `LeaveType`, `LeaveBalance`, `LeaveRequest` | Leave entitlements, balances per year, requests and approvals |
| `PublicHoliday` | Holiday calendar (excluded from leave day counts) |
| `ExpenseClaim` | Travel and expense reimbursement (submitted → approved → reimbursed) |
| `ChatThread`, `ChatMessage` | Assistant conversations: answer, citations, SQL result, action card, latency, tokens, feedback |

The first five tables keep the original `KGP_OPS.db` names and columns.

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 1 | Restructure, FastAPI backend, extended HR schema, React UI | ✅ Done |
| 2 | Knowledge base (19 policies), persistent vector DB, hybrid search + reranking, Agentic RAG with citations | ✅ Done |
| 3 | LangGraph router (policy / data / both / action), safe SQL agent with row-level security, approvals, memory, streaming chat UI | ✅ Done |
| 4 | Retrieval + end-to-end evaluation, usage analytics, Docker, documentation | ✅ Done |

## Legacy app

```bash
cd legacy && streamlit run app.py    # needs API_KEY in the root .env
```
