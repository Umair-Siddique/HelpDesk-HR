import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent, type ReactNode } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useSearchParams } from "react-router-dom";
import {
  AlertTriangle,
  Bot,
  Check,
  CheckCircle2,
  ChevronDown,
  Code2,
  Loader2,
  MessageSquarePlus,
  SendHorizontal,
  ShieldCheck,
  ThumbsDown,
  ThumbsUp,
  Trash2,
  Wrench,
  X,
} from "lucide-react";
import { api, streamSSE } from "../lib/api";
import { useCurrentUser } from "../lib/currentUser";
import { titleCase } from "../lib/format";
import type { AccessRole, AgentStep, ChatAction, ChatMessage, ChatRoute, DataResult, StatusEvent, TraceStep } from "../lib/types";
import { AnswerMarkdown, CitationCard, TraceView } from "../components/answer";
import { Badge, Button, ErrorBanner, cn, type BadgeTone } from "../components/ui";

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/** "gpt-5.4-nano + gpt-5.4-mini for route, cypher": the default model plus any per-step overrides. */
function modelSummary(defaultModel: string, stepModels: Record<string, string> = {}): string {
  const others = new Map<string, string[]>();
  for (const [step, model] of Object.entries(stepModels)) {
    if (model !== defaultModel) others.set(model, [...(others.get(model) ?? []), step]);
  }
  return [defaultModel, ...[...others].map(([model, steps]) => `${model} for ${steps.join(", ")}`)].join(" + ");
}

const SUGGESTIONS: Record<AccessRole, string[]> = {
  employee: [
    "How many annual leave days do I have left?",
    "Can I carry forward my remaining annual leave?",
    "What is the hotel limit for a Tier 1 city?",
    "Apply for casual leave next Friday",
    "If I have more than 5 annual leave days left, apply for leave on the next two working days after Christmas",
    "Which rules apply to the shift I work, and which policy defines them?",
  ],
  manager: [
    "Which of my team members have pending leave requests?",
    "How many people in my team are on the Night shift?",
    "Has anyone in my team broken a leave rule, and which policy section says so?",
    "Which rules apply to my team members on the Night shift?",
    "Show pending leave requests waiting for my approval",
  ],
  hr: [
    "How many employees are in each stream right now?",
    "Total expense claims pending approval, by category",
    "Which department took the most sick leave this year?",
    "Which policies are related to the Leave Policy, and which older policy did it replace?",
    "What is the timeline to file a POSH complaint?",
  ],
};

const ROUTE_BADGE: Partial<Record<ChatRoute, { label: string; tone: BadgeTone }>> = {
  policy: { label: "Policy answer", tone: "violet" },
  data: { label: "HR data", tone: "blue" },
  both: { label: "Policy + HR data", tone: "violet" },
  action: { label: "Action", tone: "amber" },
  agent: { label: "Agent", tone: "blue" },
  graph: { label: "Knowledge graph", tone: "green" },
};

const TOOL_NAMES: Record<string, string> = {
  get_my_leave_balance: "Checked leave balance",
  list_my_leave_requests: "Looked up leave requests",
  list_public_holidays: "Checked the holiday calendar",
  check_leave_request: "Checked the request against the leave policy",
  search_hr_policies: "Searched HR policies",
  apply_for_leave: "Prepared a leave request",
  cancel_leave_request: "Prepared a cancellation",
  submit_expense_claim: "Prepared an expense claim",
};

const ACTION_STATUS: Record<string, { label: string; tone: BadgeTone }> = {
  awaiting_approval: { label: "Waiting for your approval", tone: "amber" },
  approved: { label: "Approved", tone: "blue" },
  declined: { label: "Declined", tone: "gray" },
  done: { label: "Done", tone: "green" },
  failed: { label: "Failed", tone: "red" },
  needs_info: { label: "Needs details", tone: "blue" },
  invalid: { label: "Not possible", tone: "red" },
  unsupported: { label: "Not supported", tone: "gray" },
  expired: { label: "Expired", tone: "gray" },
};

interface LiveTurn {
  threadId: string;
  userText: string;
  statuses: StatusEvent[];
  error?: string;
}

// ---------------------------------------------------------------------------
// Pieces
// ---------------------------------------------------------------------------

function ThreadList({
  threads,
  selected,
  onSelect,
  onNew,
  onDelete,
}: {
  threads: { thread_id: string; title: string; updated_at: string | null }[];
  selected: string | null;
  onSelect: (id: string) => void;
  onNew: () => void;
  onDelete: (id: string) => void;
}) {
  return (
    <aside className="hidden w-64 shrink-0 flex-col border-r border-slate-200 lg:flex">
      <div className="p-3">
        <Button variant="secondary" className="w-full" onClick={onNew}>
          <MessageSquarePlus className="h-4 w-4" /> New conversation
        </Button>
      </div>
      <ul className="flex-1 space-y-0.5 overflow-y-auto px-2 pb-3">
        {threads.length === 0 && <li className="px-3 py-2 text-xs text-slate-500">No conversations yet.</li>}
        {threads.map((t) => (
          <li key={t.thread_id} className="group relative">
            <button
              onClick={() => onSelect(t.thread_id)}
              className={cn(
                "w-full truncate rounded-lg px-3 py-2 pr-8 text-left text-sm",
                t.thread_id === selected ? "bg-brand-50 font-medium text-brand-700" : "text-slate-700 hover:bg-slate-100",
              )}
              title={t.title}
            >
              {t.title}
            </button>
            <button
              onClick={() => onDelete(t.thread_id)}
              aria-label="Delete conversation"
              className="absolute right-2 top-1/2 hidden -translate-y-1/2 rounded p-1 text-slate-400 hover:bg-slate-200 hover:text-red-600 group-hover:block"
            >
              <Trash2 className="h-3.5 w-3.5" />
            </button>
          </li>
        ))}
      </ul>
    </aside>
  );
}

function DataTable({ data, query, language }: { data: Omit<DataResult, "sql">; query: string | null; language: "SQL" | "Cypher" }) {
  const [showSql, setShowSql] = useState(false);
  const numeric = data.columns.map((_, i) => data.rows.length > 0 && data.rows.every((r) => r[i] === null || typeof r[i] === "number"));
  return (
    <div className="mt-3 rounded-lg border border-slate-200">
      {data.rows.length > 0 && (
        <div className="max-h-72 overflow-auto">
          <table className="min-w-full text-xs">
            <thead className="sticky top-0 bg-slate-50 text-left text-slate-500">
              <tr>
                {data.columns.map((c, i) => (
                  <th key={c} className={cn("whitespace-nowrap px-3 py-2 font-medium", numeric[i] && "text-right")}>
                    {titleCase(c)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {data.rows.map((row, r) => (
                <tr key={r}>
                  {row.map((v, i) => (
                    <td key={i} className={cn("whitespace-nowrap px-3 py-1.5 text-slate-700", numeric[i] && "text-right tabular-nums")}>
                      {v === null ? "—" : typeof v === "number" ? v.toLocaleString("en-IN") : v}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <div className="flex items-center justify-between gap-2 border-t border-slate-100 px-3 py-1.5 text-xs text-slate-500 first:border-t-0">
        <span>
          {data.row_count} row{data.row_count === 1 ? "" : "s"}
          {data.truncated && " (first rows only)"}
          {data.attempts > 1 && ` · fixed after ${data.attempts} attempts`}
        </span>
        {query && (
          <button onClick={() => setShowSql((s) => !s)} className="inline-flex items-center gap-1 font-medium hover:text-slate-800">
            <Code2 className="h-3.5 w-3.5" /> {showSql ? `Hide ${language}` : `Show ${language}`}
          </button>
        )}
      </div>
      {showSql && query && (
        <div className="border-t border-slate-100 bg-slate-900 px-3 py-2">
          <pre className="overflow-x-auto whitespace-pre-wrap text-xs text-slate-100">{query}</pre>
          {data.explanation && <p className="mt-1.5 text-xs text-slate-400">{data.explanation}</p>}
          <p className="mt-1 flex items-center gap-1 text-[11px] text-emerald-400">
            <ShieldCheck className="h-3 w-3" /> Ran read-only, limited to the records you are allowed to see
          </p>
        </div>
      )}
    </div>
  );
}

function ActionCard({
  action,
  canDecide,
  busy,
  onDecide,
}: {
  action: ChatAction;
  canDecide: boolean;
  busy: boolean;
  onDecide: (approved: boolean) => void;
}) {
  const status = ACTION_STATUS[action.status] ?? { label: action.status, tone: "gray" as BadgeTone };
  if (!action.fields.length) return null;
  return (
    <div className="mt-3 rounded-lg border border-amber-200 bg-amber-50/40">
      <div className="flex items-center justify-between gap-2 border-b border-amber-100 px-3 py-2">
        <span className="text-sm font-semibold text-slate-900">{action.title}</span>
        <Badge tone={status.tone}>{status.label}</Badge>
      </div>
      <dl className="grid grid-cols-1 gap-x-4 gap-y-1.5 px-3 py-2.5 text-sm sm:grid-cols-2">
        {action.fields.map((f) => (
          <div key={f.label} className="flex justify-between gap-3 sm:block">
            <dt className="text-xs text-slate-500">{f.label}</dt>
            <dd className="font-medium text-slate-800">{f.value}</dd>
          </div>
        ))}
      </dl>
      {action.notes.length > 0 && (
        <ul className="space-y-1 border-t border-amber-100 px-3 py-2 text-xs text-amber-900">
          {action.notes.map((n) => (
            <li key={n} className="flex gap-1.5">
              <AlertTriangle className="mt-0.5 h-3 w-3 shrink-0" /> {n}
            </li>
          ))}
        </ul>
      )}
      {action.status === "awaiting_approval" && canDecide && (
        <div className="flex justify-end gap-2 border-t border-amber-100 px-3 py-2">
          <Button variant="secondary" size="sm" disabled={busy} onClick={() => onDecide(false)}>
            <X className="h-3.5 w-3.5" /> Reject
          </Button>
          <Button size="sm" disabled={busy} onClick={() => onDecide(true)}>
            <Check className="h-3.5 w-3.5" /> Approve and submit
          </Button>
        </div>
      )}
    </div>
  );
}

function AgentSteps({ steps }: { steps: AgentStep[] }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="mt-3 rounded-lg border border-slate-200 text-xs">
      <button
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center justify-between px-3 py-2 font-medium text-slate-600 hover:text-slate-900"
      >
        <span className="inline-flex items-center gap-1.5">
          <Wrench className="h-3.5 w-3.5" /> The agent used {steps.length} tool{steps.length === 1 ? "" : "s"}
        </span>
        <ChevronDown className={cn("h-3.5 w-3.5 transition-transform", open && "rotate-180")} />
      </button>
      {open && (
        <ol className="space-y-2 border-t border-slate-100 px-3 py-2">
          {steps.map((st, i) => (
            <li key={i}>
              <div className="font-medium text-slate-800">
                {i + 1}. {TOOL_NAMES[st.tool] ?? st.tool}{" "}
                <code className="rounded bg-slate-100 px-1 font-normal text-slate-600">
                  {st.tool}({Object.entries(st.args).filter(([, v]) => v != null).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(", ")})
                </code>
              </div>
              {st.result && <p className="mt-0.5 whitespace-pre-wrap text-slate-500">{st.result}</p>}
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}

function TraceDetails({ message }: { message: ChatMessage }) {
  const p = message.payload;
  if (!p) return null;
  const lines: ReactNode[] = [];
  for (const [i, t] of p.trace.entries()) {
    const step = String(t.step);
    if (step === "route")
      lines.push(
        <li key={i}>
          <b>Route</b> → {String(t.route)}
          {t.llm === false && " (instant, no LLM call)"}
          {Array.isArray(t.search_queries) && t.search_queries.length > 0 && <> · searches: {(t.search_queries as string[]).join(" | ")}</>}
        </li>,
      );
    else if (step === "policy")
      lines.push(
        <li key={i}>
          <b>Agentic RAG</b> · {String(t.attempts)} attempt(s)
          <div className="mt-1 pl-3">
            <TraceView trace={(t.rag as TraceStep[]) ?? []} />
          </div>
        </li>,
      );
    else if (step === "data")
      lines.push(
        <li key={i}>
          <b>SQL agent</b> ({String(t.scope)} scope)
          <ul className="mt-1 space-y-1 pl-3">
            {(t.attempts as { attempt: number; sql: string | null; error?: string; rows?: number }[]).map((a) => (
              <li key={a.attempt}>
                #{a.attempt}: <code className="rounded bg-slate-100 px-1">{a.sql ?? "no query"}</code>{" "}
                {a.error ? <span className="text-red-600">→ {a.error}</span> : a.rows !== undefined && `→ ${a.rows} rows`}
              </li>
            ))}
          </ul>
        </li>,
      );
    else if (step === "graph")
      lines.push(
        <li key={i}>
          <b>Knowledge graph</b> ({String(t.scope ?? "")} scope)
          <ul className="mt-1 space-y-1 pl-3">
            {((t.attempts as { attempt: number; cypher: string | null; error?: string; rows?: number }[]) ?? []).map((a) => (
              <li key={a.attempt}>
                #{a.attempt}: <code className="rounded bg-slate-100 px-1">{a.cypher ?? "no query"}</code>{" "}
                {a.error ? <span className="text-red-600">→ {a.error}</span> : a.rows !== undefined && `→ ${a.rows} rows`}
              </li>
            ))}
          </ul>
        </li>,
      );
    else if (step === "agent")
      lines.push(
        <li key={i}>
          <b>Agent</b> → {((t.tools as string[]) ?? []).join(" → ") || "no tools"}
        </li>,
      );
    else if (step === "action") lines.push(<li key={i}><b>Action</b> → {String(t.status)}</li>);
    else if (step === "confirm") lines.push(<li key={i}><b>Human approval</b> → {t.approved ? "approved" : "rejected"}</li>);
    else if (step === "execute") lines.push(<li key={i}><b>Saved</b> → {t.ok ? `record #${String(t.record_id)}` : String(t.error)}</li>);
  }
  const usage = p.usage;
  return (
    <div className="mt-2 rounded-lg bg-slate-50 p-3 text-xs text-slate-600">
      {p.standalone_question && (
        <p className="mb-2">
          <b>Understood as:</b> {p.standalone_question}
        </p>
      )}
      <ol className="space-y-1.5">{lines}</ol>
      <p className="mt-2 text-slate-500">
        {message.latency_ms !== null && `${(message.latency_ms / 1000).toFixed(1)} s`}
        {usage && ` · ${usage.total_tokens.toLocaleString()} tokens (${usage.input_tokens} in / ${usage.output_tokens} out)`}
        {usage?.cost_usd != null && ` · $${usage.cost_usd.toFixed(5)}`}
      </p>
    </div>
  );
}

function AssistantMessage({
  message,
  isLastAction,
  busy,
  onDecide,
  onFeedback,
}: {
  message: ChatMessage;
  isLastAction: boolean;
  busy: boolean;
  onDecide: (approved: boolean) => void;
  onFeedback: (rating: 1 | -1 | null) => void;
}) {
  const [activeCite, setActiveCite] = useState<number | null>(null);
  const [showSources, setShowSources] = useState(false);
  const [showDetails, setShowDetails] = useState(false);
  const p = message.payload;
  const badge = message.route ? ROUTE_BADGE[message.route] : undefined;
  const citations = p?.citations ?? [];

  const cite = (id: number) => {
    setShowSources(true);
    setActiveCite(id);
    setTimeout(() => document.getElementById(`m${message.message_id}-c${id}`)?.scrollIntoView({ block: "nearest", behavior: "smooth" }), 50);
  };

  return (
    <div className="flex gap-3">
      <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-brand-50 text-brand-600">
        <Bot className="h-4 w-4" />
      </div>
      <div className="min-w-0 flex-1">
        {badge && (
          <div className="mb-1 flex flex-wrap items-center gap-1.5">
            <Badge tone={badge.tone}>{badge.label}</Badge>
            {p?.policy?.grounded && (
              <span className="inline-flex items-center gap-1 text-xs text-emerald-700">
                <CheckCircle2 className="h-3.5 w-3.5" /> Verified against {citations.length} source{citations.length === 1 ? "" : "s"}
              </span>
            )}
          </div>
        )}
        <div className="rounded-xl rounded-tl-sm border border-slate-200 bg-white px-4 py-3 shadow-sm">
          <AnswerMarkdown text={message.content} onCite={cite} />
          {p?.agent && p.agent.steps.length > 0 && <AgentSteps steps={p.agent.steps} />}
          {p?.data && (p.data.rows.length > 0 || p.data.sql) && <DataTable data={p.data} query={p.data.sql} language="SQL" />}
          {p?.graph && (p.graph.rows.length > 0 || p.graph.cypher) && (
            <DataTable data={p.graph} query={p.graph.cypher} language="Cypher" />
          )}
          {p?.action && (
            <ActionCard action={p.action} canDecide={isLastAction} busy={busy} onDecide={onDecide} />
          )}
          {citations.length > 0 && (
            <div className="mt-3 border-t border-slate-100 pt-2">
              <button
                onClick={() => setShowSources((s) => !s)}
                className="inline-flex items-center gap-1 text-xs font-medium text-slate-500 hover:text-slate-800"
              >
                <ChevronDown className={cn("h-3.5 w-3.5 transition-transform", showSources && "rotate-180")} />
                {citations.length} source{citations.length === 1 ? "" : "s"}
              </button>
              {showSources && (
                <ul className="mt-2 space-y-2">
                  {citations.map((c) => (
                    <CitationCard
                      key={c.id}
                      c={c}
                      anchorId={`m${message.message_id}-c${c.id}`}
                      active={activeCite === c.id}
                      onOpen={(docId) => window.open(api.policyFileUrl(docId), "_blank")}
                    />
                  ))}
                </ul>
              )}
            </div>
          )}
        </div>
        <div className="mt-1 flex items-center gap-1 text-slate-400">
          <button
            aria-label="Helpful"
            onClick={() => onFeedback(message.feedback === 1 ? null : 1)}
            className={cn("rounded p-1 hover:bg-slate-100", message.feedback === 1 && "text-emerald-600")}
          >
            <ThumbsUp className="h-3.5 w-3.5" />
          </button>
          <button
            aria-label="Not helpful"
            onClick={() => onFeedback(message.feedback === -1 ? null : -1)}
            className={cn("rounded p-1 hover:bg-slate-100", message.feedback === -1 && "text-red-600")}
          >
            <ThumbsDown className="h-3.5 w-3.5" />
          </button>
          {p && p.trace.length > 0 && (
            <button onClick={() => setShowDetails((s) => !s)} className="ml-1 rounded px-1.5 py-0.5 text-xs hover:bg-slate-100 hover:text-slate-700">
              {showDetails ? "Hide details" : "How I answered"}
            </button>
          )}
        </div>
        {showDetails && <TraceDetails message={message} />}
      </div>
    </div>
  );
}

function UserBubble({ text }: { text: string }) {
  return (
    <div className="flex justify-end">
      <div className="max-w-[80%] whitespace-pre-wrap rounded-xl rounded-tr-sm bg-brand-600 px-4 py-2.5 text-sm text-white">{text}</div>
    </div>
  );
}

function LiveStatus({ live, onRetry }: { live: LiveTurn; onRetry?: () => void }) {
  const last = live.statuses.at(-1);
  return (
    <div className="flex gap-3">
      <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-brand-50 text-brand-600">
        <Bot className="h-4 w-4" />
      </div>
      <div className="min-w-0 flex-1 rounded-xl rounded-tl-sm border border-slate-200 bg-white px-4 py-3 text-sm shadow-sm">
        {live.error ? (
          <div className="flex items-start justify-between gap-3 text-red-700">
            <span className="flex gap-2">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" /> {live.error}
            </span>
            {onRetry && (
              <Button variant="secondary" size="sm" onClick={onRetry}>
                Retry
              </Button>
            )}
          </div>
        ) : (
          <ol className="space-y-1">
            {live.statuses.slice(0, -1).map((s, i) => (
              <li key={i} className="flex items-center gap-2 text-xs text-slate-500">
                <Check className="h-3.5 w-3.5 text-emerald-600" /> {s.label.replace(/…$/, "")}
              </li>
            ))}
            <li className="flex items-center gap-2 text-slate-700">
              <Loader2 className="h-4 w-4 animate-spin text-brand-600" /> {last?.label ?? "Thinking…"}
            </li>
          </ol>
        )}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Page
// ---------------------------------------------------------------------------

export default function Assistant() {
  const qc = useQueryClient();
  const { user } = useCurrentUser();
  const userId = user?.employee_id ?? 0;
  const [params, setParams] = useSearchParams();
  const selected = params.get("t");
  const [live, setLive] = useState<LiveTurn | null>(null);
  const [draft, setDraft] = useState("");
  // Links from other pages can prefill a question: /assistant?ask=...
  useEffect(() => {
    const ask = params.get("ask");
    if (ask) {
      setDraft(ask);
      setParams((p) => {
        p.delete("ask");
        return p;
      }, { replace: true });
    }
  }, [params, setParams]);
  const lastSent = useRef<string>("");
  const bottom = useRef<HTMLDivElement>(null);
  const prevUser = useRef(userId);

  const status = useQuery({ queryKey: ["chat", "status"], queryFn: api.assistantStatus });
  const threads = useQuery({ queryKey: ["chat", "threads", userId], queryFn: () => api.chatThreads(userId), enabled: userId > 0 });
  const messages = useQuery({
    queryKey: ["chat", "messages", selected, userId],
    queryFn: () => api.chatMessages(selected!, userId),
    enabled: !!selected && userId > 0,
  });

  // Conversations belong to a user: switching "Acting as" starts fresh.
  useEffect(() => {
    if (prevUser.current !== userId) {
      prevUser.current = userId;
      setLive(null);
      setParams({}, { replace: true });
    }
  }, [userId, setParams]);

  useEffect(() => {
    bottom.current?.scrollIntoView({ block: "end", behavior: "smooth" });
  }, [messages.data, live]);

  const select = (id: string | null) => {
    setLive(null);
    setParams(id ? { t: id } : {});
  };

  const deleteThread = useMutation({
    mutationFn: (id: string) => api.deleteChatThread(id, userId),
    onSuccess: (_d, id) => {
      if (id === selected) select(null);
      qc.invalidateQueries({ queryKey: ["chat", "threads", userId] });
    },
  });

  const feedback = useMutation({
    mutationFn: ({ id, rating }: { id: number; rating: 1 | -1 | null }) => api.chatFeedback(id, { employee_id: userId, rating }),
    onSuccess: (m) => {
      qc.setQueryData<ChatMessage[]>(["chat", "messages", m.thread_id, userId], (old = []) =>
        old.map((x) => (x.message_id === m.message_id ? m : x)),
      );
      qc.invalidateQueries({ queryKey: ["chat", "stats"] });
    },
  });

  const busy = live !== null && !live.error;

  async function runStream(threadId: string, path: string, body: unknown, userText: string, isAction = false) {
    const key = ["chat", "messages", threadId, userId];
    setLive({ threadId, userText, statuses: [] });
    try {
      await streamSSE(path, body, (event, data) => {
        if (event === "user_message" || event === "assistant_message") {
          qc.setQueryData<ChatMessage[]>(key, (old = []) => [...old, data as ChatMessage]);
          if (event === "user_message") setLive((l) => l && { ...l, userText: "" });
        } else if (event === "message_updated") {
          const m = data as ChatMessage;
          qc.setQueryData<ChatMessage[]>(key, (old = []) => old.map((x) => (x.message_id === m.message_id ? m : x)));
        } else if (event === "status") {
          setLive((l) => l && { ...l, statuses: [...l.statuses, data as StatusEvent] });
        } else if (event === "error") {
          setLive((l) => l && { ...l, error: (data as { detail: string }).detail });
        }
      });
      setLive((l) => (l?.error ? l : null));
    } catch (e) {
      setLive((l) => l && { ...l, error: e instanceof Error ? e.message : String(e) });
    } finally {
      qc.invalidateQueries({ queryKey: ["chat", "threads", userId] });
      qc.invalidateQueries({ queryKey: ["chat", "stats"] });
      // An approved action changes leave/expense data shown on other pages.
      if (isAction) qc.invalidateQueries({ predicate: (q) => q.queryKey[0] !== "chat" });
    }
  }

  async function send(text: string) {
    const content = text.trim();
    if (!content || !user || busy) return;
    setDraft("");
    lastSent.current = content;
    let threadId = selected;
    if (!threadId) {
      try {
        const t = await api.createChatThread(user.employee_id);
        threadId = t.thread_id;
        qc.setQueryData<ChatMessage[]>(["chat", "messages", threadId, userId], []);
        setParams({ t: threadId });
      } catch (e) {
        setLive({ threadId: "", userText: content, statuses: [], error: e instanceof Error ? e.message : String(e) });
        return;
      }
    }
    await runStream(threadId, `/chat/threads/${threadId}/messages`, { employee_id: user.employee_id, content }, content);
  }

  const decide = (messageId: number, approved: boolean) => {
    if (!selected || !user) return;
    runStream(selected, `/chat/threads/${selected}/resume`, { employee_id: user.employee_id, message_id: messageId, approved }, "", true);
  };

  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    send(draft);
  };
  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      send(draft);
    }
  };

  const list = selected ? (messages.data ?? []) : [];
  const lastActionId = [...list].reverse().find((m) => m.payload?.action?.status === "awaiting_approval")?.message_id;
  const showLive = live && (live.threadId === selected || !live.threadId);
  const empty = list.length === 0 && !showLive;
  const llmMissing = status.data && !status.data.llm_configured;

  return (
    <div className="-my-4 flex h-[calc(100dvh-8.5rem)] min-h-[520px] overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
      <ThreadList
        threads={threads.data ?? []}
        selected={selected}
        onSelect={select}
        onNew={() => select(null)}
        onDelete={(id) => deleteThread.mutate(id)}
      />
      <section className="flex min-w-0 flex-1 flex-col">
        <header className="flex items-center justify-between gap-3 border-b border-slate-200 px-4 py-3 sm:px-6">
          <div className="min-w-0">
            <h1 className="truncate text-base font-semibold text-slate-900">HR Assistant</h1>
            <p className="truncate text-xs text-slate-500">
              Policies with citations · your HR records · leave and expense requests with your approval
            </p>
          </div>
          <div className="flex items-center gap-2">
            {status.data && (
              <span
                className="hidden text-xs text-slate-400 sm:inline"
                title={Object.entries(status.data.step_models ?? {})
                  .map(([step, model]) => `${step}: ${model}`)
                  .join("\n")}
              >
                {modelSummary(status.data.llm_model, status.data.step_models)}
                {status.data.reasoning_effort && ` · ${status.data.reasoning_effort} effort`}
              </span>
            )}
            <Button variant="secondary" size="sm" className="lg:hidden" onClick={() => select(null)}>
              <MessageSquarePlus className="h-3.5 w-3.5" /> New
            </Button>
          </div>
        </header>

        <div className="flex-1 overflow-y-auto px-4 py-5 sm:px-6">
          {llmMissing && (
            <div className="mb-4 rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-900">
              No OpenAI key is configured. Add <code>OPENAI_API_KEY</code> to <code>.env</code> and restart the backend.
            </div>
          )}
          {messages.error && <ErrorBanner error={messages.error} />}
          {empty ? (
            <div className="mx-auto max-w-xl py-8 text-center">
              <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-xl bg-brand-50 text-brand-600">
                <Bot className="h-6 w-6" />
              </div>
              <h2 className="mt-4 text-lg font-semibold text-slate-900">
                Hi{user ? ` ${user.name.split(" ")[0]}` : ""}, how can I help?
              </h2>
              <p className="mt-1 text-sm text-slate-500">
                Answers come from ABC Corporation's policies and the HR system, limited to what your role ({user?.access_role ?? "…"}) can see.
              </p>
              <div className="mt-6 flex flex-col gap-2">
                {(SUGGESTIONS[user?.access_role ?? "employee"] ?? []).map((s) => (
                  <button
                    key={s}
                    disabled={busy || !user}
                    onClick={() => send(s)}
                    className="rounded-lg border border-slate-200 px-4 py-2.5 text-left text-sm text-slate-700 hover:border-brand-500 hover:bg-brand-50 disabled:opacity-50"
                  >
                    {s}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="mx-auto max-w-3xl space-y-5">
              {list.map((m) =>
                m.role === "user" ? (
                  <UserBubble key={m.message_id} text={m.content} />
                ) : (
                  <AssistantMessage
                    key={m.message_id}
                    message={m}
                    isLastAction={m.message_id === lastActionId}
                    busy={busy}
                    onDecide={(approved) => decide(m.message_id, approved)}
                    onFeedback={(rating) => feedback.mutate({ id: m.message_id, rating })}
                  />
                ),
              )}
              {showLive && live.userText && <UserBubble text={live.userText} />}
              {showLive && (
                <LiveStatus
                  live={live}
                  onRetry={live.error && lastSent.current ? () => send(lastSent.current) : undefined}
                />
              )}
            </div>
          )}
          <div ref={bottom} />
        </div>

        <form onSubmit={onSubmit} className="border-t border-slate-200 px-4 py-3 sm:px-6">
          <div className="mx-auto flex max-w-3xl items-end gap-2 rounded-xl border border-slate-300 bg-white px-3 py-2 focus-within:border-brand-500 focus-within:ring-2 focus-within:ring-brand-100">
            <textarea
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={onKeyDown}
              rows={Math.min(6, Math.max(1, draft.split("\n").length))}
              maxLength={2000}
              placeholder="Ask about a policy, your leave or expenses, or ask me to apply for leave…"
              className="max-h-40 flex-1 resize-none bg-transparent py-1 text-sm text-slate-800 placeholder:text-slate-400 focus:outline-none"
              disabled={!user}
            />
            <Button type="submit" size="sm" disabled={!draft.trim() || busy || !user} aria-label="Send">
              {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <SendHorizontal className="h-4 w-4" />}
            </Button>
          </div>
          <p className="mx-auto mt-1.5 max-w-3xl text-center text-[11px] text-slate-400">
            The assistant can make mistakes. Check important answers against the cited policy. Nothing is submitted without your approval.
          </p>
        </form>
      </section>
    </div>
  );
}
