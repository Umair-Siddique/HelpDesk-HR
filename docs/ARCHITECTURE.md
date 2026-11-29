# Architecture

This document explains how the HR Helpdesk & Workforce Assistant is built and why each
technology was chosen. For setup, see the [README](../README.md).

## 1. System overview

```mermaid
flowchart LR
    U[Employee / Manager / HR] --> FE[React SPA<br/>TanStack Query, SSE client]
    FE -- REST + Server-Sent Events --> API[FastAPI]
    API --> SVC[Service layer<br/>leave, expenses, workforce rules]
    API --> AG[Assistant graph<br/>LangGraph]
    AG --> RAG[Agentic RAG subgraph]
    AG --> SQL[Text-to-SQL agent]
    AG --> ACT[HR actions]
    ACT --> SVC
    SVC --> DB[(SQLite<br/>HR database)]
    SQL -- read-only, row-level scoped --> DB
    RAG --> VS[(Chroma<br/>vector index)]
    RAG --> BM[BM25 index<br/>in memory]
    RAG --> RR[FlashRank<br/>cross-encoder]
    AG --> CK[(SQLite checkpointer<br/>memory + paused approvals)]
    AG --> LLM[OpenAI<br/>gpt-5.4-nano]
```

Three layers, each with one job:

| Layer | Responsibility | Key rule |
|---|---|---|
| `api/routes` | HTTP: validate input, shape output | No business logic |
| `services` | Business rules (leave balance, advance notice, overlaps, expense states) | The **only** place rules live, shared by the UI and the AI |
| `rag`, `assistant` | AI: retrieval, routing, SQL generation, actions | AI never writes to the database directly; it calls services |

## 2. The assistant graph

```mermaid
flowchart TD
    S([START]) --> R{route}
    R -- greeting / thanks --> C
    R -- policy --> P[policy: Agentic RAG]
    R -- data --> D[data: Text-to-SQL]
    R -- both --> P & D
    R -- action --> AP[action_prepare]
    R -- off_topic --> C
    AP -- missing info / rule violated --> C
    AP -- valid --> CF[confirm ⏸ interrupt]
    CF -- Approve / Reject --> EX[execute]
    EX --> C
    P --> C[compose]
    D --> C
    C --> E([END])
```

| Node | What it does | LLM calls |
|---|---|---|
| `route` | Picks the route, rewrites the message as a standalone question using the chat history, and writes 1–3 search queries. Greetings and thanks are matched by a regex and skip the LLM. | 0–1 |
| `policy` | Runs the Agentic RAG subgraph: retrieve, grade, (retry), generate, verify. The router's queries let it skip planning. | 3 (up to 6 with retries) |
| `data` | Generates SQL, runs it through the SQL guard, retries once with the error, then summarises the rows. An empty result needs no summary call. | 2 (up to 3) |
| `action_prepare` | Extracts the action (structured output), then validates it with the service rules: balance, notice, overlap, permissions. | 1 |
| `confirm` | `interrupt()` pauses the run. The checkpointer stores it until the user clicks Approve or Reject. | 0 |
| `execute` | Calls the same service function the UI uses. The rules are re-checked at this point. | 0 |
| `compose` | Builds the reply. A "both" turn merges the two answers with one call; other routes need no call. | 0–1 |

All LLM outputs are **structured** (Pydantic models), so the graph branches on typed
fields such as `route`, `sufficient`, `grounded` and `sql`, never on parsed free text.

### Streaming

`POST /api/chat/threads/{id}/messages` returns Server-Sent Events:

- `user_message`
- one or more `status` events, such as "Searching HR policies…", "Running the query…" or "Checking the answer against the sources…"
- `assistant_message` (or `error`)
- `done`

The graph runs in a worker thread and pushes events into a queue. This keeps LangGraph's
context on a single thread, and the answer is still saved if the browser disconnects.
Tokens are **not** streamed before the groundedness check: users only see an answer after
it has been verified against the sources.

## 3. Retrieval (Agentic RAG)

1. **Ingestion**: Markdown front matter or PDF info fields provide `doc_id`, `version`,
   `effective_date`, `status` and `owner`. Documents are chunked by section, and each chunk
   is prefixed with its path, e.g. "Leave Policy > 4.2 Sick Leave", so it can be understood
   out of context. A SHA-256 manifest re-embeds only new or changed documents.
2. **Hybrid search**: vector top-20 (paraphrases) plus BM25 top-20 (exact terms such as
   "PF", "POSH" or "INR 7,000"), fused with Reciprocal Rank Fusion. Results filter to
   `status=active`, so superseded policies stay for audit but are never quoted.
3. **Rerank**: a cross-encoder reads query and passage together and keeps the top 6.
4. **Grade**: the LLM keeps the relevant passages. If they are not enough, it rewrites the
   queries using what is missing, and gives up after 2 attempts.
5. **Generate**: the answer uses only the kept passages, with `[n]` citations.
6. **Verify**: the LLM checks every claim against the passages and regenerates once without
   the unsupported claims.

Measured on 70 labelled questions, hybrid + rerank raises hit@3 from **88.6%**
(vector only, the legacy approach) to **94.3%**.

## 4. Text-to-SQL safety and row-level security

The model writes SQL, so the database itself must make unsafe or out-of-scope queries
impossible. Prompt instructions alone are not enough. Every query passes all five layers:

| # | Layer | Stops |
|---|---|---|
| 1 | Static check: one statement, starts with `SELECT` or `WITH`, length limit | Obvious writes, stacked statements |
| 2 | Read-only connection (`mode=ro`, `PRAGMA query_only`) | Any write to the file |
| 3 | SQLite **authorizer** callback: only reads of the 10 HR tables and safe functions | `PRAGMA`, `ATTACH`, `CREATE`, `sqlite_master`, `load_extension`, … |
| 4 | **Row-level security**: personal tables are shadowed by `TEMP VIEW`s filtered to the user's scope. Reading the base table (`main.LeaveRequest`) is refused by the authorizer. | Reading other employees' leave, balances or expenses |
| 5 | Progress-handler timeout (5 s) and row cap (200) | Runaway recursive queries, huge results |

Scope by role:

- **employee**: own records only
- **manager**: own records and those of direct reports
- **HR**: all records

The directory tables (Employee, Shift, Stream, …) are visible to everyone.

Blocked or failing SQL is returned to the model with the error message for one
self-correction attempt. The SQL safety tests (`tests/test_sql_guard.py`) bypass layer 1
on purpose, to prove layers 2–4 hold on their own.

## 5. Actions with human approval

1. The LLM extracts the action and its fields. The acting employee always comes from the session, never from the model.
2. `prepare_action` validates the action with the **same service functions as the UI**
   (`check_leave_application`, the expense rules, manager/HR permissions) and builds a
   preview card, for example working days and the balance after the request. Nothing is written.
3. `interrupt()` pauses the graph. The card appears with *Approve and submit* and *Reject*.
4. On *Approve*, the graph resumes from the checkpoint and `execute` calls the service, which
   re-checks every rule (the balance may have changed in the meantime).
5. If the user sends a new message instead, the pending approval is marked **expired** and can no longer be approved.

## 6. Memory and conversation storage

| Store | Holds | Why |
|---|---|---|
| LangGraph SQLite checkpointer (`checkpoints.db`) | The graph state per thread: message history and any paused approval | Durable execution: follow-ups work, and approvals survive a restart |
| `ChatThread` / `ChatMessage` tables | What the UI shows: answer, citations, SQL result, action card, latency, tokens, feedback | Listing, feedback and analytics are product data, not an execution log |

Only the last 6 messages are sent to the router, which keeps the token cost per turn flat.
Fields that belong to a single turn (route, policy, data, action, trace) are reset at the
start of each turn.

## 7. Cost and latency controls

| Control | Effect |
|---|---|
| `gpt-5.4-nano`, reasoning effort `low`, `max_tokens` cap | Cheapest capable model; small hidden reasoning budget |
| Router also writes the search queries | Saves one call per policy question |
| Regex fast path for greetings and thanks; fixed off-topic reply | 0 tokens for chit-chat |
| No summary call for empty SQL results; no merge call when one branch is empty | Fewer calls |
| Local embeddings and reranker (fastembed, FlashRank) | Indexing and reranking cost nothing |
| Policy and data branches run in parallel for "both" questions | Lower latency |
| Token usage recorded on every message (`UsageMetadataCallbackHandler`) | Cost per answer is visible on the Dashboard |

## 8. Technology choices

| Choice | Why | Alternatives considered |
|---|---|---|
| **FastAPI** | Async-capable, Pydantic validation, OpenAPI docs, streaming responses | Flask (no typing or validation), Django (heavier than needed) |
| **SQLAlchemy 2** | Typed models, works on SQLite now and Postgres later without code changes | Raw SQL (no migrations path) |
| **SQLite** | Zero setup for the demo. Its authorizer API makes row-level security for LLM SQL simple. | Postgres (use RLS policies when deploying for real) |
| **LangGraph** | Explicit state machine: conditional routing, parallel branches, retries, `interrupt()` for human approval, checkpointed memory | Plain LangChain agents (opaque loops, hard to test), CrewAI (less control) |
| **Chroma** | Embedded and persistent, metadata filters (`status`, `category`), no server | FAISS (no metadata filtering or persistence by default), pgvector (needs Postgres) |
| **BM25 + RRF** | Catches exact terms that embeddings blur; RRF needs no score calibration | Vector + rerank without BM25 (91.4% vs 94.3% hit@3) |
| **FlashRank cross-encoder** | Local and fast on CPU (ONNX), clearly better ranking | Cohere Rerank (paid API), no reranker |
| **fastembed** | Free local embeddings, so the retrieval eval runs offline | OpenAI embeddings (supported, slightly paid) |
| **React + TanStack Query** | Typed UI, server-state caching, optimistic chat updates | Streamlit (the legacy app: hard to build approvals and role-based UI) |
| **SSE** | One-way progress stream over plain HTTP; works through nginx | WebSockets (two-way, more moving parts) |
| **Docker Compose + nginx** | One command to run; nginx serves the SPA and proxies the API with SSE-friendly settings | |

## 9. Testing strategy

75 tests run in about 10 seconds with **no API key and no tokens**. A `ScriptedLLM` replaces
ChatOpenAI and returns pre-written structured outputs, and `DeterministicFakeEmbedding`
replaces the embedding model.

| Suite | Covers |
|---|---|
| `test_api.py` | Leave and expense rules through the REST API |
| `test_rag.py` | Front matter, chunking, incremental ingest, BM25, superseded filter, RAG retry / regenerate / give-up paths |
| `test_sql_guard.py` | 23 safety cases: writes, PRAGMA, ATTACH, `sqlite_master`, `load_extension`, `main.` bypass via subquery and CTE, role scoping, row cap, timeout, file unchanged |
| `test_assistant.py` | Routing, fast path, router-planned RAG, SQL self-correction within scope, parallel "both", interrupt → approve / reject, missing info, rule violations, permissions, memory across turns |
| `test_chat_api.py` | SSE event sequence, thread ownership, approval over HTTP, double-approve 409, expiry, feedback and stats |
| `test_leave_rules.py` | Leave Policy limits on apply and approve, back-to-back requests, row-scoped violations table, REST report |
| `test_eval.py` | Scoring functions of the evaluation harness |
| `test_concurrency.py` | Lazy components (vector store, retriever, graphs) are built exactly once under concurrent first requests |

## 10. Known limitations and next steps

- **Identity** is the "Acting as" switcher. Production would use SSO or JWT and take `employee_id` from the token.
- **SQLite** suits a demo. For production, move to Postgres with native row-level security and a read-only role.
- **Groundedness** is checked by the same small model. A stronger judge model, or an NLI checker, could be used for high-stakes topics.
- The **knowledge base** is file-based. An HR admin upload screen with versioning would make updates self-service.
- **Observability**: LangSmith tracing is wired through the environment variables; add dashboards for cost and latency per route.
