import { useMemo, useState, type FormEvent } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { AnswerMarkdown, CitationCard, TraceView } from "../components/answer";
import {
  BookOpen,
  CheckCircle2,
  ChevronDown,
  Download,
  FileText,
  RefreshCw,
  Search,
  ShieldAlert,
  Sparkles,
} from "lucide-react";
import { api } from "../lib/api";
import { formatDate, titleCase } from "../lib/format";
import type { AskResponse, PolicyDocument } from "../lib/types";
import { useToast } from "../components/toast";
import {
  Badge,
  Button,
  Card,
  Drawer,
  EmptyState,
  ErrorBanner,
  Input,
  PageHeader,
  Spinner,
  Table,
  Tabs,
  Td,
  Textarea,
  cn,
} from "../components/ui";

type Tab = "ask" | "search" | "documents";

const EXAMPLES = [
  "How many sick leaves do I get and when do I need a medical certificate?",
  "What is the hotel limit when I travel to Mumbai?",
  "Can I work from home if I'm in the Support team?",
  "What is the night shift allowance and when is it paid?",
  "Compare the notice period for managers and employees on probation",
  "How many days of annual leave can I carry forward?",
];

const CATEGORY_TONE: Record<string, "blue" | "green" | "amber" | "violet" | "gray" | "red"> = {
  leave: "green",
  attendance: "blue",
  finance: "amber",
  payroll: "amber",
  benefits: "violet",
  conduct: "red",
  "it-security": "gray",
  talent: "blue",
  lifecycle: "violet",
};

// ---------------------------------------------------------------------------
// Ask (Agentic RAG)
// ---------------------------------------------------------------------------

function AskPanel({ llmReady, onOpenDoc }: { llmReady: boolean; onOpenDoc: (docId: string) => void }) {
  const [question, setQuestion] = useState("");
  const [result, setResult] = useState<AskResponse | null>(null);
  const [activeCite, setActiveCite] = useState<number | null>(null);
  const [showTrace, setShowTrace] = useState(false);

  const ask = useMutation({
    mutationFn: (q: string) => api.askPolicy({ question: q }),
    onSuccess: (r) => {
      setResult(r);
      setActiveCite(null);
    },
  });

  const submit = (e?: FormEvent, q = question) => {
    e?.preventDefault();
    if (q.trim().length < 2) return;
    setQuestion(q);
    ask.mutate(q.trim());
  };

  const focusCitation = (id: number) => {
    setActiveCite(id);
    document.getElementById(`citation-${id}`)?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  };

  return (
    <div className="grid gap-6 lg:grid-cols-[1fr_22rem]">
      <div className="space-y-6">
        <Card>
          <form onSubmit={submit} className="space-y-3">
            <Textarea
              rows={2}
              placeholder="Ask about leave, travel, expenses, payroll, WFH, conduct…"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) submit(e);
              }}
            />
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs text-slate-500">Answers come only from the policy documents, with sources.</span>
              <Button type="submit" loading={ask.isPending} disabled={!llmReady}>
                <Sparkles className="h-4 w-4" /> Ask
              </Button>
            </div>
          </form>
          {!llmReady && (
            <p className="mt-3 text-xs text-amber-700">Set OPENAI_API_KEY in .env to enable answers. Search still works without it.</p>
          )}
        </Card>

        <ErrorBanner error={ask.error} />
        {ask.isPending && <Spinner label="Planning, searching, grading and writing the answer…" />}

        {result && !ask.isPending && (
          <Card
            title={result.standalone_question}
            actions={
              <div className="flex items-center gap-2">
                {result.grounded === true && (
                  <Badge tone="green">
                    <CheckCircle2 className="mr-1 h-3 w-3" /> Fact-checked
                  </Badge>
                )}
                {result.grounded === false && (
                  <Badge tone="amber">
                    <ShieldAlert className="mr-1 h-3 w-3" /> Partly unverified
                  </Badge>
                )}
                <span className="text-xs text-slate-500">
                  {(result.latency_ms / 1000).toFixed(1)}s · {result.attempts} search{result.attempts === 1 ? "" : "es"}
                </span>
              </div>
            }
          >
            <AnswerMarkdown text={result.answer} onCite={focusCitation} />
            <button
              onClick={() => setShowTrace((s) => !s)}
              className="mt-4 inline-flex items-center gap-1 text-xs font-medium text-slate-500 hover:text-slate-800"
            >
              <ChevronDown className={cn("h-3.5 w-3.5 transition-transform", showTrace && "rotate-180")} />
              How this answer was found
            </button>
            {showTrace && (
              <div className="mt-3 rounded-lg bg-slate-50 p-3">
                <TraceView trace={result.trace} />
              </div>
            )}
          </Card>
        )}
      </div>

      <div className="space-y-6">
        {result && result.citations.length > 0 && (
          <Card title={`Sources (${result.citations.length})`}>
            <ul className="space-y-2">
              {result.citations.map((c) => (
                <CitationCard key={c.id} c={c} active={activeCite === c.id} onOpen={onOpenDoc} />
              ))}
            </ul>
          </Card>
        )}
        <Card title="Try asking">
          <ul className="space-y-1.5">
            {EXAMPLES.map((q) => (
              <li key={q}>
                <button
                  onClick={() => submit(undefined, q)}
                  disabled={!llmReady || ask.isPending}
                  className="w-full rounded-lg px-2 py-1.5 text-left text-sm text-slate-700 hover:bg-slate-50 disabled:opacity-50"
                >
                  {q}
                </button>
              </li>
            ))}
          </ul>
        </Card>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Search inspector (hybrid retrieval, no LLM)
// ---------------------------------------------------------------------------

const Rank = ({ value }: { value: number | null }) =>
  value ? <span className="tabular-nums">#{value}</span> : <span className="text-slate-300">—</span>;

function SearchPanel({ onOpenDoc }: { onOpenDoc: (docId: string) => void }) {
  const [query, setQuery] = useState("");
  const [includeSuperseded, setIncludeSuperseded] = useState(false);
  const search = useMutation({ mutationFn: api.searchPolicies });

  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (query.trim().length >= 2) search.mutate({ query: query.trim(), k: 10, include_superseded: includeSuperseded });
  };

  return (
    <Card>
      <form onSubmit={submit} className="mb-4 flex flex-wrap items-center gap-3">
        <div className="relative min-w-64 flex-1">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
          <Input className="pl-9" placeholder="e.g. hotel limit Mumbai, PF contribution, unwell" value={query} onChange={(e) => setQuery(e.target.value)} />
        </div>
        <label className="flex items-center gap-2 text-sm text-slate-600">
          <input type="checkbox" checked={includeSuperseded} onChange={(e) => setIncludeSuperseded(e.target.checked)} />
          Include superseded
        </label>
        <Button type="submit" loading={search.isPending}>
          Search
        </Button>
      </form>
      <p className="mb-4 text-xs text-slate-500">
        Shows the hybrid retriever's raw output: each passage's rank in vector (semantic) search and in BM25 keyword search, the fused
        RRF score, and the final cross-encoder rerank score that sets the order.
      </p>
      <ErrorBanner error={search.error} />
      {search.data &&
        (search.data.length === 0 ? (
          <EmptyState>No passages found.</EmptyState>
        ) : (
          <Table head={["Passage", "Vector", "BM25", "RRF", "Rerank"]}>
            {search.data.map((r) => (
              <tr key={r.chunk_id} className="align-top">
                <Td>
                  <button onClick={() => onOpenDoc(r.metadata.doc_id)} className="text-left font-medium text-slate-900 hover:text-brand-600">
                    {r.metadata.title}
                  </button>
                  <span className="text-slate-500"> › {r.metadata.section}</span>
                  {r.metadata.status !== "active" && (
                    <span className="ml-2">
                      <Badge tone="red">{r.metadata.status}</Badge>
                    </span>
                  )}
                  <p className="mt-1 line-clamp-2 max-w-2xl text-xs text-slate-500">{r.text}</p>
                </Td>
                <Td>
                  <Rank value={r.vector_rank} />
                </Td>
                <Td>
                  <Rank value={r.bm25_rank} />
                </Td>
                <Td className="tabular-nums text-slate-600">{r.rrf_score.toFixed(4)}</Td>
                <Td className="tabular-nums font-medium">{r.rerank_score?.toFixed(3) ?? "—"}</Td>
              </tr>
            ))}
          </Table>
        ))}
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Documents
// ---------------------------------------------------------------------------

function DocumentsPanel({ docs, onOpenDoc }: { docs: PolicyDocument[]; onOpenDoc: (docId: string) => void }) {
  const grouped = useMemo(() => {
    const map = new Map<string, PolicyDocument[]>();
    for (const d of docs) map.set(d.category, [...(map.get(d.category) ?? []), d]);
    return [...map.entries()].sort(([a], [b]) => a.localeCompare(b));
  }, [docs]);

  return (
    <div className="space-y-6">
      {grouped.map(([category, items]) => (
        <section key={category}>
          <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">{titleCase(category.replace("-", " "))}</h3>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {items.map((d) => (
              <button
                key={d.doc_id}
                onClick={() => onOpenDoc(d.doc_id)}
                className={cn(
                  "rounded-xl border bg-white p-4 text-left shadow-sm transition hover:border-brand-500",
                  d.status !== "active" ? "border-dashed border-slate-300 opacity-75" : "border-slate-200",
                )}
              >
                <div className="flex items-start justify-between gap-2">
                  <FileText className="mt-0.5 h-4 w-4 shrink-0 text-slate-400" />
                  <div className="min-w-0 flex-1">
                    <div className="text-sm font-medium text-slate-900">{d.title}</div>
                    <div className="mt-0.5 text-xs text-slate-500">
                      v{d.version} · effective {formatDate(d.effective_date)} · {d.owner}
                    </div>
                  </div>
                </div>
                <div className="mt-3 flex flex-wrap gap-1.5">
                  <Badge tone={CATEGORY_TONE[d.category] ?? "gray"}>{d.category}</Badge>
                  <Badge>{d.file_type.toUpperCase()}</Badge>
                  <Badge>{d.chunks} chunks</Badge>
                  {d.status !== "active" && <Badge tone="red">{d.status}</Badge>}
                  {!d.indexed && <Badge tone="amber">not indexed</Badge>}
                </div>
              </button>
            ))}
          </div>
        </section>
      ))}
    </div>
  );
}

function DocumentDrawer({ docId, onClose }: { docId: string | null; onClose: () => void }) {
  const { data, isLoading, error } = useQuery({
    queryKey: ["policies", docId],
    queryFn: () => api.policy(docId!),
    enabled: docId !== null,
  });
  return (
    <Drawer
      open={docId !== null}
      onClose={onClose}
      title={
        data ? (
          <div>
            <div className="text-lg font-semibold text-slate-900">{data.title}</div>
            <div className="text-sm text-slate-500">
              v{data.version} · effective {formatDate(data.effective_date)} · {data.source}
            </div>
          </div>
        ) : (
          "Policy"
        )
      }
    >
      <ErrorBanner error={error} />
      {isLoading && <Spinner />}
      {data && (
        <>
          <div className="flex flex-wrap items-center gap-2">
            {data.status !== "active" && <Badge tone="red">{data.status}</Badge>}
            {data.keywords.map((k) => (
              <Badge key={k}>{k}</Badge>
            ))}
            <a href={api.policyFileUrl(data.doc_id)} className="ml-auto inline-flex items-center gap-1 text-sm text-brand-600 hover:underline">
              <Download className="h-4 w-4" /> {data.file_type.toUpperCase()}
            </a>
          </div>
          {data.file_type === "pdf" ? (
            <pre className="whitespace-pre-wrap text-sm leading-relaxed text-slate-700">{data.content}</pre>
          ) : (
            <div className="prose prose-sm prose-slate max-w-none">
              <Markdown remarkPlugins={[remarkGfm]}>{data.content}</Markdown>
            </div>
          )}
        </>
      )}
    </Drawer>
  );
}

// ---------------------------------------------------------------------------

export default function KnowledgeBase() {
  const qc = useQueryClient();
  const toast = useToast();
  const [tab, setTab] = useState<Tab>("ask");
  const [openDoc, setOpenDoc] = useState<string | null>(null);
  const status = useQuery({ queryKey: ["policy-status"], queryFn: api.policyStatus });
  const docs = useQuery({ queryKey: ["policies"], queryFn: api.policies });

  const reindex = useMutation({
    mutationFn: () => api.reindexPolicies(false),
    onSuccess: (r) => {
      qc.invalidateQueries({ queryKey: ["policies"] });
      qc.invalidateQueries({ queryKey: ["policy-status"] });
      const changed = r.added.length + r.updated.length + r.removed.length;
      toast(changed ? `Re-indexed ${changed} document(s), ${r.chunks_written} chunks` : "Index is already up to date");
    },
    onError: (e) => toast(e.message, "error"),
  });

  const s = status.data;
  return (
    <>
      <PageHeader
        title="Policy Knowledge Base"
        subtitle="Agentic RAG over ABC Corporation's HR and finance policies"
        actions={
          <>
            <Tabs
              value={tab}
              onChange={setTab}
              options={[
                { value: "ask", label: "Ask" },
                { value: "search", label: "Search inspector" },
                { value: "documents", label: `Documents${docs.data ? ` (${docs.data.length})` : ""}` },
              ]}
            />
            <Button variant="secondary" onClick={() => reindex.mutate()} loading={reindex.isPending}>
              <RefreshCw className="h-4 w-4" /> Re-index
            </Button>
          </>
        }
      />

      {s && (
        <div className="mb-6 flex flex-wrap gap-x-6 gap-y-2 rounded-xl border border-slate-200 bg-white px-4 py-3 text-xs text-slate-600 shadow-sm">
          <span className="flex items-center gap-1.5">
            <BookOpen className="h-3.5 w-3.5" /> <b className="text-slate-900">{s.documents}</b> documents ·{" "}
            <b className="text-slate-900">{s.chunks}</b> chunks
          </span>
          <span>
            Embeddings: <b className="text-slate-900">{s.embedding_model}</b>
          </span>
          <span>
            Reranker: <b className="text-slate-900">{s.reranker ?? "off"}</b>
          </span>
          <span>
            LLM: <b className="text-slate-900">{s.llm_model}</b>{" "}
            {s.llm_configured ? <Badge tone="green">key set</Badge> : <Badge tone="amber">no key</Badge>}
          </span>
          {s.last_ingested_at && <span>Indexed {new Date(s.last_ingested_at).toLocaleString("en-GB")}</span>}
        </div>
      )}
      <ErrorBanner error={status.error} />

      {tab === "ask" && <AskPanel llmReady={!!s?.llm_configured} onOpenDoc={setOpenDoc} />}
      {tab === "search" && <SearchPanel onOpenDoc={setOpenDoc} />}
      {tab === "documents" && (docs.isLoading ? <Spinner /> : <DocumentsPanel docs={docs.data ?? []} onOpenDoc={setOpenDoc} />)}

      <DocumentDrawer docId={openDoc} onClose={() => setOpenDoc(null)} />
    </>
  );
}
