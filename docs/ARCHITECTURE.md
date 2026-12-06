# Architecture

This document explains how the HR Helpdesk & Workforce Assistant is built and why each
technology was chosen. For setup, see the [README](../README.md).

## 1. System overview

Read the diagram from top to bottom: the browser sends every request to the backend, the
backend either applies a business rule or asks the AI assistant, and everything is stored in
the four stores at the bottom. Dotted arrows are read-only access.

```mermaid
flowchart TB
    user(["Employee, manager or HR user"])

    subgraph browser["① Browser: React web app"]
        direction LR
        pages["HR pages<br/>Leave, Expenses, Employees,<br/>Dashboard, Knowledge Graph"]
        chat["HR Assistant<br/>chat window"]
    end

    subgraph backend["② Backend: FastAPI"]
        direction TB
        routes["API routes<br/>receive requests, no business rules"]
        subgraph assistant["③ AI assistant: LangGraph"]
            direction LR
            router{"Router<br/>picks one path"}
            rag["Policy answers<br/>Agentic RAG"]
            sql["Data answers<br/>Text-to-SQL"]
            act["Actions and agent<br/>wait for Approve"]
            cypher["Relationship answers<br/>Text-to-Cypher"]
            router --> rag & sql & act & cypher
        end
        services["Services<br/>every business rule: balances, notice,<br/>overlaps, leave limits, expense steps"]
    end

    subgraph stores["④ Storage"]
        direction LR
        vec[("Policy index<br/>Chroma + BM25")]
        hrdb[("HR database<br/>SQLite")]
        kg[("Knowledge graph<br/>Neo4j, rebuilt from<br/>the HR data")]
        mem[("Chat memory<br/>checkpoints")]
    end

    openai["OpenAI<br/>nano or mini, per step"]

    user --> pages & chat
    pages -- "REST" --> routes
    chat -- "REST + live progress (SSE)" --> routes
    routes -- "forms" --> services
    routes -- "chat messages" --> router
    act -- "same rules as the forms" --> services
    services -- "read + write" --> hrdb
    rag -.-> vec
    sql -. "only rows the user may see" .-> hrdb
    cypher -. "only records the user may see" .-> kg
    assistant --- mem
    assistant --- openai
```

How one request travels, for example *"Apply for casual leave on 10 December"* in the chat:

1. **Browser**: the chat window sends the message to the backend and shows progress as it arrives.
2. **Backend**: the API route hands chat messages to the assistant (form submissions go straight
   to the services).
3. **Assistant**: the router picks the path. Here it is an action: the request is read from the
   message, checked by the **same service function as the Leave form**, and shown as an approval
   card. The run pauses (its state is saved in chat memory) until the user clicks Approve.
4. **Storage**: only after Approve does the service write the request to the HR database. AI-written
   SQL and Cypher can only read, and only the rows and records the user is allowed to see.

Three layers, each with one job:

| Layer | Responsibility | Key rule |
|---|---|---|
| `api/routes` | HTTP: validate input, shape output | No business logic |
| `services` | Business rules (leave balance, advance notice, overlaps, expense states) | The **only** place rules live, shared by the UI and the AI |
| `rag`, `assistant`, `graph` | AI: retrieval, routing, SQL and Cypher generation, actions, the agent, the knowledge graph | AI never writes to the database directly; it calls services |

## 2. The assistant graph

```mermaid
flowchart TD
    S([START]) --> R{route}
    R -- greeting / thanks --> C
    R -- policy --> P[policy: Agentic RAG]
    R -- data --> D[data: Text-to-SQL]
    R -- both --> P & D
    R -- action --> AP[action_prepare]
    R -- agent --> AG[agent: tool-calling, @tool functions]
    R -- graph --> G[graph: Text-to-Cypher on Neo4j]
    R -- off_topic --> C
    AG -- change requested --> AGC[tool pauses ⏸ interrupt]
    AGC -- Approve / Reject --> AG
    AG --> C
    G --> C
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
| `agent` | A LangChain tool-calling agent (`create_agent`) with 8 `@tool` functions: leave balance, leave requests, holidays, rule check, policy search, and three that change data (apply, cancel, submit expense). It decides which tools to call and in what order. Change tools pause for approval. | 2–6 |
| `graph` | Writes a Cypher query against the knowledge graph (schema and examples in the prompt), runs it read-only and scoped to the user, retries once with the error, then summarises the rows with their policy section. | 2 (up to 3) |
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

Measured on 70 labelled questions, hybrid + rerank **halves the retrieval misses**: the right
section is outside the top 3 for 4 questions instead of 8 with vector search only (the legacy
approach). In hit@3 terms that is 94.3% against 88.6%; on a 70-question set the gain is 4 questions.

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

## 5b. The tool-calling agent

Fixed routes are fast and predictable, but some requests need several steps whose order depends
on earlier results: *"If I have more than 5 annual leave days left, apply for the 14th and 15th."*
The router sends these to the agent, a LangChain `create_agent` loop running as one LangGraph node.

| Tool | Kind | Notes |
|---|---|---|
| `get_my_leave_balance`, `list_my_leave_requests`, `list_public_holidays` | Read | Only the signed-in user's data |
| `check_leave_request` | Read | Runs every leave rule without saving: working days, balance after, or the rule that blocks it |
| `search_hr_policies` | Read | The same hybrid search + reranker as the RAG branch |
| `apply_for_leave`, `cancel_leave_request`, `submit_expense_claim` | Change | Validated by the service rules, then `interrupt()` shows an approval card; nothing is saved before *Approve* |

- **Identity:** tools have no `employee_id` argument. They read the user from LangGraph's run
  context (`AgentContext`), which the assistant sets from the session.
- **Built once:** the agent is compiled once, so LangGraph can show the steps it took before an
  approval pause; after *Approve* it resumes inside the same tool call.
- **Bounded:** `recursion_limit` (16 steps) stops a looping agent with a clear message.
- **API detail:** OpenAI only allows tool calls together with a reasoning effort on the Responses API,
  so the agent step uses it; the structured-output steps stay on Chat Completions.

## 5c. Knowledge graph (GraphRAG on Neo4j)

Some questions follow a chain of relationships across records and policies: *"Has anyone in my
team broken a leave rule, and which policy section says so?"* is team → leave requests → broken
rule → section → policy. The knowledge graph stores those links explicitly.

```mermaid
flowchart LR
    E[Employee] -- REPORTS_TO --> E
    E -- REQUESTED --> L[LeaveRequest] -- OF_TYPE --> T[LeaveType]
    L -- BREAKS --> R[Rule] -- DEFINED_IN --> S[Section]
    P[Policy] -- HAS_SECTION --> S
    R -- APPLIES_TO --> T & SH[Shift] & ST[Stream] & EC[ExpenseCategory]
    E -- WORKS_SHIFT --> SH
    E -- IN_STREAM --> ST
    P -- RELATED_TO / SUPERSEDES --> P
```

- **Built from:** the HR database (employees, managers, allocations, leave requests), the 19
  policies (sections, related-policy links, the superseded 2024 leave policy), and rules.
- **Rules from two sources:** the limits the app enforces (`leave_rules.py`), and 443 rules extracted
  once from the policies by an LLM (`app/graph/extract.py`, gpt-5.4-mini, about $0.15). Every
  extracted rule must quote its policy word for word and its number must appear in the quote;
  15 that did not were rejected. The result is a reviewable file, `data/graph/policy_rules.json`,
  so building the graph needs no LLM.
- **Violations:** the rule engine's findings become `BREAKS` relationships to the enforced rules.
- **Freshness:** a fingerprint of the HR data, policies and rules is stored in the graph; when it
  changes, the next graph question rebuilds the graph first (about 1,300 nodes, a few seconds).
- **Text-to-Cypher safety** (same idea as the SQL agent):
  1. Static check: read clauses only; no `CREATE/MERGE/DELETE/SET/REMOVE/DROP`, procedure `CALL`,
     `LOAD CSV`, APOC, or multiple statements.
  2. HR queries run in a **read transaction**, where Neo4j itself rejects writes.
  3. **Row-level security** for employees and managers: Neo4j Community has no per-user views, so the
     query runs in a transaction that first removes the leave records the user may not see, then
     runs the query, and is **always rolled back**. Transaction isolation means no other session
     ever sees the removal and nothing is ever saved.
  4. Time limit and row cap. Errors go back to the model for one retry.
- **Direction-free matching:** relationships between two different node types can only point one
  way, so they are matched without direction; this removes "arrow written backwards" mistakes.
  `REPORTS_TO`, `SUPERSEDES` and `RELATED_TO` keep their direction because it carries meaning.
- **Explorer:** the Knowledge Graph page draws the neighbourhood of a person or a policy (fixed
  queries, same scoping).

The graph is optional: without `NEO4J_URI` the route is switched off and graph-style questions go
to the SQL agent, which reads the same violations through the `LeavePolicyViolation` table.

## 6. Memory and conversation storage

| Store | Holds | Why |
|---|---|---|
| LangGraph SQLite checkpointer (`checkpoints.db`) | The graph state per thread: message history and any paused approval | Durable execution: follow-ups work, and approvals survive a restart |
| `ChatThread` / `ChatMessage` tables | What the UI shows: answer, citations, SQL result, action card, latency, tokens, feedback | Listing, feedback and analytics are product data, not an execution log |

Only the last 6 messages are sent to the router (each cut to 400 characters) and to the agent,
which keeps the token cost per turn flat however long the chat gets. The full history stays
saved; it just isn't sent. The router rewrites every follow-up into a complete question
("and casual leave?" becomes "How many casual leave days do I have left?"), and the policy,
SQL and Cypher steps receive only that rewritten question, so they need no history at all.
HR chats are short, so 6 messages are enough. For long conversations the next step would be a
running summary of the older messages (one extra small call every few turns), not a bigger
window. Fields that belong to a single turn (route, policy, data, action, trace) are reset at
the start of each turn.

## 7. Cost and latency controls

| Control | Effect |
|---|---|
| `gpt-5.4-nano` for 10 of 12 steps, reasoning effort `low`, `max_tokens` cap | Cheapest capable model; small hidden reasoning budget |
| `gpt-5.4-mini` only for the router and the Cypher writer (`LLM_STEP_MODELS`) | The steps where nano measurably failed; same 50/50 as mini everywhere at about half the cost (section 9b) |
| Router also writes the search queries | The policy search skips its own planning call: 4 AI calls per policy question instead of 5 |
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
| **BM25 + RRF** | Catches exact terms that embeddings blur; RRF needs no score calibration | Vector + rerank without BM25 (6 misses of 70 instead of 4) |
| **FlashRank cross-encoder** | Local and fast on CPU (ONNX), clearly better ranking | Cohere Rerank (paid API), no reranker |
| **fastembed** | Free local embeddings, so the retrieval eval runs offline | OpenAI embeddings (supported, slightly paid) |
| **React + TanStack Query** | Typed UI, server-state caching, optimistic chat updates | Streamlit (the legacy app: hard to build approvals and role-based UI) |
| **SSE** | One-way progress stream over plain HTTP; works through nginx | WebSockets (two-way, more moving parts) |
| **Neo4j** (graph) | The standard graph database; Cypher is readable and well known to LLMs; free Community edition in Docker | A graph library in Python (no query language for the LLM), Neptune (managed, AWS only) |
| **LangChain `create_agent`** | Tool-calling loop with `@tool` functions, run as one LangGraph node so approvals and memory still work | A hand-written ReAct loop |
| **RAGAS + own judge** | RAGAS for standard faithfulness / relevancy / correctness scores; a rubric judge for HR-specific grading, calibrated before use | RAGAS only (no calibration), human grading only (does not scale) |
| **Docker Compose + nginx** | One command to run; nginx serves the SPA and proxies the API with SSE-friendly settings | |

## 9. Testing strategy

105 tests run in about 10 seconds with **no API key and no tokens** (3 more run against a live
Neo4j with `NEO4J_TESTS=1`). A `ScriptedLLM` replaces ChatOpenAI and returns pre-written
structured outputs, a `FakeToolModel` returns pre-written tool calls for the agent, and
`DeterministicFakeEmbedding` replaces the embedding model.

| Suite | Covers |
|---|---|
| `test_api.py` | Leave and expense rules through the REST API |
| `test_rag.py` | Front matter, chunking, incremental ingest, BM25, superseded filter, RAG retry / regenerate / give-up paths |
| `test_sql_guard.py` | 23 safety cases: writes, PRAGMA, ATTACH, `sqlite_master`, `load_extension`, `main.` bypass via subquery and CTE, role scoping, row cap, timeout, file unchanged |
| `test_assistant.py` | Routing, fast path, router-planned RAG, SQL self-correction within scope, parallel "both", interrupt → approve / reject, missing info, rule violations, permissions, memory across turns |
| `test_chat_api.py` | SSE event sequence, thread ownership, approval over HTTP, double-approve 409, expiry, feedback and stats |
| `test_leave_rules.py` | Leave Policy limits on apply and approve, back-to-back requests, row-scoped violations table, REST report |
| `test_eval.py` | Scoring functions of the evaluation harness |
| `test_agent.py` | Agent: check-then-apply with approval, reject saves nothing, rule violation reported back, read-only tools, no `employee_id` argument, step limit |
| `test_graph.py` | Cypher safety (11 attack cases), direction relaxing, rule-extraction checks, graph assembly, graph route with a fake store; plus opt-in live Neo4j tests for scoping, rollback, read-only transactions and rebuilds (`NEO4J_TESTS=1`) |
| `test_models.py` | Per-step model selection, Responses API for tool steps, cost per model including cached tokens |
| `test_concurrency.py` | Lazy components (vector store, retriever, graphs) are built exactly once under concurrent first requests |

## 9b. Evaluation and model choice

| Harness | What it measures | Size |
|---|---|---|
| `eval/retrieval_eval.py` | hit@1, hit@3, MRR per retrieval strategy (no LLM) | 70 questions |
| `eval/assistant_eval.py` | Exact checks: route, facts, citation, not-found, SQL/graph execution accuracy against gold queries under the same scope, agent tool use, actions, prompt attacks, DB file unchanged | 50 cases |
| `eval/judge_eval.py` | RAGAS 0.4 (faithfulness, answer relevancy, answer correctness, context precision, context recall) and a 1-5 rubric judge (gpt-5.4-mini) against reference answers; the judge is calibrated each run (reference vs a copy with one number changed) and sees the same source list as the user | 23 questions |
| `eval/compare_models.py` | Side-by-side table of tagged runs | |

Results of the model comparison (1 December 2026):

| | nano everywhere | mini everywhere | mini for `route` + `cypher` (default) |
|---|---|---|---|
| Cases passed | 44/50 | 50/50 | 50/50 (two runs) |
| Route accuracy | 89% | 100% | 100% |
| RAGAS faithfulness | 0.89 | 0.97 | 0.96 |
| Judge correctness (1-5) | 5.00 | 4.96 | 4.96 |
| Cost per 1,000 questions | $0.96 | $3.18 | $1.63 |
| p95 latency | 16.9 s | 10.4 s | 9.9 s |

Nano's failures were routing (5 of 6); its answer writing scored as well as mini's when routed
correctly, so only the router (and the Cypher writer, which failed once in an earlier nano run)
use mini. RAGAS scores vary between runs (the same not-found answer scored 0.89 and 0.39 answer
correctness in two runs), so they are read as trends next to the exact checks and the judge.
For "not found" answers only answer correctness is computed: RAGAS scores a correct refusal 0 on
relevancy by design, and there are no claims to check for faithfulness.

## 10. Concurrency and scale (this is a POC)

The system works end to end and is tested, but it is a proof of concept, not a load-tested
production deployment.

- **What is concurrent today:** FastAPI runs normal endpoints in a threadpool (about 40 threads), the
  policy search and ask endpoints call `run_in_threadpool` explicitly, and each assistant answer runs in
  a background worker thread that streams progress over Server-Sent Events. Policy and data branches
  run in parallel inside one answer.
- **What limits it:** one server process; SQLite allows one writer at a time; the reranker runs on
  the CPU; the graph's per-user scoping takes write locks inside its rolled-back transaction, so
  concurrent scoped graph queries wait for each other; and OpenAI rate limits.
- **How it would scale to hundreds of users:** Postgres instead of SQLite (native row-level
  security, Postgres checkpointer for chat memory), async LLM calls, several API workers behind a
  load balancer, Neo4j Enterprise fine-grained access control (or per-tenant databases) instead of
  the rollback scoping, caching of frequent policy answers, rate limiting per user, and a load test
  (for example with Locust) to set the numbers.

## 11. Known limitations and next steps

- **Identity** is the "Acting as" switcher. Production would use SSO or JWT and take `employee_id` from the token.
- **SQLite** suits a demo. For production, move to Postgres with native row-level security and a read-only role.
- **Groundedness** is checked by the same small model. A stronger judge model, or an NLI checker, could be used for high-stakes topics.
- The **knowledge base** is file-based. An HR admin upload screen with versioning would make updates self-service.
- **Observability**: LangSmith tracing is wired through the environment variables; add dashboards for cost and latency per route.
