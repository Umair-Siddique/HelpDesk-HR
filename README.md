# AI HR Helpdesk & Workforce Assistant

An HR self-service platform for **ABC Corporation** (a sample 120-person company) with a GenAI
assistant built on **LangGraph**. It answers policy questions with citations, answers questions
about HR records in plain English, takes actions after the employee approves them, and answers
relationship questions from a **Neo4j knowledge graph**.

- **Agentic RAG** over 19 versioned HR and finance policies: hybrid search (vector + BM25),
  cross-encoder re-ranking, self-grading with query rewrites, `[n]` citations and a fact-check
  before the answer is shown.
- **Safe Text-to-SQL**: read-only, checked by the database engine itself, with **row-level
  security** (employees see their own records, managers their team's, HR everyone's).
- **Knowledge graph (GraphRAG)**: employees, teams, leave records and policy rules linked in
  Neo4j; the assistant writes Cypher for multi-hop questions such as *"has anyone in my team broken
  a leave rule, and which policy section says so?"*. Rules were extracted from the policies by an
  LLM, each one quoted word for word and checked.
- **Tool-calling agent**: a LangChain `create_agent` with `@tool` functions for multi-step
  requests (*"if I have more than 5 annual leave days left, apply for the 14th and 15th"*).
- **Human in the loop**: anything that changes data shows an approval card and pauses the graph
  (`interrupt()`); nothing is saved before *Approve*.
- **Evaluated**: retrieval benchmark, 50-case end-to-end evaluation, RAGAS + a calibrated LLM
  judge, and a model comparison that decided which step gets which model (50/50 cases at about
  half the cost of using the bigger model everywhere).

**Where it started:** a Streamlit chatbot with FAISS vector search over 2 short policy text files
and an SQL agent behind a LangGraph router (kept in `legacy/`). That prototype's search had no
sources, and its SQL agent could write to the database. This project rebuilds both properly
(Agentic RAG over 19 versioned policies; read-only, row-scoped Text-to-SQL) and adds the knowledge
graph, the agent, approvals, per-step models and the evaluation.

This is a working proof of concept (see [Concurrency and scale](#concurrency-and-scale)).
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) explains the design and the reasons behind each choice.

## Architecture

```
frontend/  React 19 + TypeScript + Vite + Tailwind CSS + TanStack Query
   │  /api (Vite proxy in dev, nginx in Docker) · Server-Sent Events for the assistant
backend/   FastAPI + SQLAlchemy 2 + Pydantic + LangGraph + LangChain
   app/
     api/routes/   HTTP layer (thin): workforce, hr, policy, chat, graph
     services/     business rules: leave policy + leave_rules.py, expense workflow, allocations
     rag/          knowledge base: loaders, chunking, Chroma index, hybrid retriever, Agentic RAG graph,
                   model router (a model per step)
     assistant/    main LangGraph graph: router, SQL agent + SQL guard, HR actions, tool-calling agent,
                   chat service
     graph/        knowledge graph: rule extraction, graph build, Cypher guard, scoped Neo4j store
     db/ schemas/ core/
   data/           policies/ (19 docs, MD + PDF), graph/policy_rules.json (extracted rules)
   eval/           retrieval, end-to-end, RAGAS/judge evaluations and the model comparison
   tests/          pytest, no API key needed (fake embeddings, scripted LLM, fake tool-calling model)
legacy/    original Streamlit chatbot, kept as the baseline
```

Each request goes **route → service → ORM**. Every business rule lives in `services/`, and the
UI, the assistant's actions and the agent's tools call the same functions, so they enforce the
same rules. The Leave Policy limits live in `services/leave_rules.py`; they are checked on apply
and approve, listed by `GET /api/leave/violations` and the **Leave → Policy checks** tab, and
linked into the knowledge graph.

### The assistant

```
                      ┌─ policy ──► Agentic RAG (retrieve → grade → generate → verify) ─────┐
                      ├─ data ────► Text-to-SQL (read-only, row-level security, self-correcting)┤
                      ├─ both ────► policy ‖ data in parallel ──────────────────────────────┤
 message ─► route ────┼─ action ──► prepare ─► ⏸ employee approves ─► execute ────────────┼─► compose ─► reply
  (1 LLM call;        ├─ agent ───► tool-calling agent (@tool); changes pause ⏸ for approval ┤
   greetings: none)   ├─ graph ───► Text-to-Cypher on the Neo4j knowledge graph (scoped) ──────┤
                      └─ smalltalk / off-topic (fixed reply, no LLM) ──────────────────────────┘
```

- **Router**: one structured LLM call picks the route, rewrites follow-ups into a standalone
  question (memory), splits mixed questions, and writes the policy search queries.
- **Text-to-SQL safety**: static checks, a read-only connection, the SQLite authorizer, row-level
  security through per-user views, and a timeout plus row cap. Errors go back to the LLM once.
- **Knowledge graph**: read-only Cypher (static check + read transaction for HR); for employees
  and managers the query runs in a transaction that hides other people's leave records and is
  always rolled back. The graph rebuilds itself when the HR data, policies or rules change.
- **Agent**: 8 `@tool` functions bound to the signed-in user through LangGraph's run context; the
  3 that change data pause for approval; a step limit stops loops.
- **Memory**: LangGraph's SQLite checkpointer keeps each conversation and any paused approval.
- **Models**: each of the 12 AI steps can use its own model (`LLM_STEP_MODELS`). The default, chosen
  from the comparison below, is `gpt-5.4-mini` for the router and the Cypher writer and
  `gpt-5.4-nano` for the other 10 steps, with low reasoning effort and an output cap.

### RAG pipeline

```
 policies/*.md|*.pdf ──► load (front matter / PDF info: doc_id, version, effective date, status)
                     ──► section-aware chunking + context header ("Leave Policy > 4.2 Sick Leave")
                     ──► embed ──► Chroma (persistent; only new/changed docs re-embedded)

 question ──► retrieve: vector top-20 + BM25 top-20 ──► RRF fusion ──► cross-encoder rerank ──► top 6
          ──► grade (LLM keeps relevant passages; not enough? rewrite queries and retry, max 2)
          ──► generate (answer only from passages, [n] citations)
          ──► verify (every claim supported? if not, regenerate once)
```

## Evaluation

**Retrieval** (`python -m eval.retrieval_eval`, 70 labelled questions, no LLM):

| Strategy | Misses (right section not in the top 3) | hit@1 | hit@3 | MRR@10 |
|---|---|---|---|---|
| Vector only (the original chatbot's approach) | 8 of 70 | 78.6% | 88.6% | 0.852 |
| BM25 only | 16 of 70 | 61.4% | 77.1% | 0.696 |
| Hybrid (RRF) | 10 of 70 | 72.9% | 85.7% | 0.801 |
| Vector + rerank (no BM25) | 6 of 70 | 78.6% | 91.4% | 0.849 |
| **Hybrid + rerank** | **4 of 70** | **78.6%** | **94.3%** | **0.860** |

Hybrid search with re-ranking **halves the retrieval misses** compared with plain vector search
(8 → 4 of 70 questions). It is a small test set, so the gain is 4 questions.

**End-to-end assistant** (`python -m eval.assistant_eval --all`): 50 labelled cases covering
policy answers, "not in the policies", data questions, policy + data, memory, actions, the agent,
the knowledge graph and prompt attacks. Scoring is exact: route, key facts, cited document,
SQL and graph results compared with hand-written gold queries run under the same user's access,
the agent's tool use, actions, and the database file unchanged afterwards.

**Answer quality** (`python -m eval.judge_eval`): RAGAS faithfulness, answer relevancy, answer
correctness, context precision and context recall, plus a 1-5 LLM-judge rubric, on 23 questions
with hand-written reference answers. The judge (gpt-5.4-mini) is calibrated first: it must score
the reference answers high and deliberately corrupted copies low.

**Model choice** (`python -m eval.compare_models nano mini mixed`): the same 50 cases and 23
quality questions, run with three model setups. Full table: [model_comparison.md](backend/eval/results/model_comparison.md).

| | nano for every step | mini for every step | **mini for router + Cypher, nano for 10 steps (default)** |
|---|---|---|---|
| Cases passed (all checks) | 44/50 | 50/50 | **50/50** (in two runs) |
| Route accuracy | 89% | 100% | **100%** |
| RAGAS faithfulness | 0.89 | 0.97 | **0.96** |
| LLM judge correctness (1-5) | 5.00 | 4.96 | **4.96** |
| Cost per 1,000 questions | $0.96 | $3.18 | **$1.63** |
| Median / p95 latency | 4.7 s / 16.9 s | 5.3 s / 10.4 s | **5.0 s / 9.9 s** |

Five of nano's six failures were the router picking the wrong path (which also made those answers
slow and expensive); when it routed correctly, its answers scored as well as mini's. So only the
router and the Cypher writer use `gpt-5.4-mini`: the same results as mini everywhere at about half
the cost. The judge is calibrated in every run (5/5).

**Tests:** `cd backend && pytest` (no API key, no tokens). `NEO4J_TESTS=1 pytest` adds live Neo4j
tests for graph scoping, rollback, read-only transactions and rebuilds.

## Run it

There are two ways to run the app. **Use one of them, not both.** They keep separate copies of
the data, so a leave request made in one does not appear in the other.

| | **Option 1: Docker** (to use or demo the app) | **Option 2: local development** (to change the code) |
|---|---|---|
| Open | http://localhost:8080 | http://localhost:5173 |
| What starts | Neo4j, the backend and the web app, already connected | You start the backend and the web app; Neo4j is optional |
| Knowledge graph | Always on | Only if you start Neo4j and set `NEO4J_*` in `.env` (step 2 below) |
| After pulling new code | `docker compose up --build` | Restart the backend; the web app reloads by itself |
| Needs | Docker Desktop | Python 3.12, Node 20+ (and Docker only for Neo4j) |

Both need an OpenAI key: `cp .env.example .env`, then set `OPENAI_API_KEY` in `.env`.

### Option 1: Docker

```bash
docker compose up --build                     # then open http://localhost:8080
```

Three containers start: Neo4j, the FastAPI backend (it creates and seeds the database on the
first start) and nginx (serves the React app and passes the assistant's live progress through).
Always keep `--build` after pulling new code; without it Docker reuses the old image.

### Option 2: local development

```bash
# 1. Backend (terminal 1)
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt        # + backend/requirements-eval.txt for RAGAS
cd backend
python -m app.db.seed                         # creates + seeds data/hr_helpdesk.db
uvicorn app.main:app --reload --port 8000     # API docs: http://localhost:8000/docs

# 2. Knowledge graph (optional): start Neo4j once...
docker run -d --name hr-neo4j -p 127.0.0.1:7474:7474 -p 127.0.0.1:7687:7687 \
  -e NEO4J_AUTH=neo4j/your-password neo4j:5.26-community
#    ...then set these in .env and restart the backend (the graph builds itself on first use):
#    NEO4J_URI=bolt://localhost:7687   NEO4J_USER=neo4j   NEO4J_PASSWORD=your-password

# 3. Web app (terminal 2)
cd frontend && npm install && npm run dev     # http://localhost:5173
```

If the Knowledge Graph page says *"The knowledge graph is turned off"*, step 2 was skipped:
`NEO4J_URI` is empty in `.env`. Everything else works without it. After a restart of your
computer, start Neo4j again with `docker start hr-neo4j`.

If port 8000 is busy, run the API with `--port 8001` and start the web app with
`API_TARGET=http://127.0.0.1:8001 npm run dev`.

In both options, the **"Acting as"** selector at the top switches between HR, manager and
employee users; the assistant, approvals, data access and the graph explorer follow the
selected user's role.

### LangSmith tracing (optional)

No code changes are needed: LangChain and LangGraph send traces to LangSmith when these are
set in `.env` (create an API key at smith.langchain.com under Settings → API Keys):

```bash
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_PROJECT=hr-helpdesk     # traces appear under this project name
# LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com   # only for an EU-region account
```

Then restart the backend: `docker compose up -d --force-recreate backend` for Docker (a plain
`restart` keeps the old settings), or stop and start `uvicorn` for local development. Each
chat message then shows up as a trace with every step inside it (router, search, SQL,
answer), with the prompt, the output, tokens and time for each step. Set `LANGSMITH_TRACING=false` to stop.
The tests never send traces.

## Concurrency and scale

This is a **working proof of concept**, not a load-tested production system. FastAPI serves
endpoints from a threadpool, the slow AI work runs in background threads and streams progress,
and the policy and data branches run in parallel. What limits it today: one server process,
SQLite's single writer, the CPU re-ranker, the graph's per-user scoping (concurrent scoped graph
queries wait for each other) and OpenAI rate limits. For hundreds of concurrent users the plan is Postgres
(with native row-level security and a Postgres checkpointer), async LLM calls, several API
workers, Neo4j access control instead of the rollback scoping, caching and rate limits, and then
a load test.

## Data model

| Table | Purpose |
|---|---|
| `Employee` | Directory, plus `manager_id`, `access_role` (employee/manager/hr) and `employment_type` |
| `Role`, `Shift`, `Stream` | Org setup |
| `EmployeeAllocation` | Role/shift/stream history (`end_date IS NULL` = current) |
| `LeaveType`, `LeaveBalance`, `LeaveRequest` | Leave entitlements, balances per year, requests and approvals |
| `PublicHoliday` | Holiday calendar (excluded from leave day counts) |
| `ExpenseClaim` | Travel and expense reimbursement (submitted → approved → reimbursed) |
| `ChatThread`, `ChatMessage` | Assistant conversations: answer, citations, results, action card, latency, tokens, feedback |

The knowledge graph (Neo4j) is built from these tables plus the policies and rules; see
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#5c-knowledge-graph-graphrag-on-neo4j).

## Legacy app

```bash
cd legacy && streamlit run app.py    # the original chatbot; needs API_KEY in the root .env
```
