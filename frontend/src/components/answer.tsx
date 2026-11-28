import { useState, type ReactNode } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { ChevronDown } from "lucide-react";
import { formatDate } from "../lib/format";
import type { Citation, TraceStep } from "../lib/types";
import { cn } from "./ui";

/** Shared answer rendering for the Knowledge Base "Ask" tab and the HR Assistant. */

export function AnswerMarkdown({ text, onCite }: { text: string; onCite: (id: number) => void }) {
  // Turn "[2]" markers into links we can render as citation chips.
  const linked = text.replace(/\[(\d+)\](?!\()/g, "[$1](#cite-$1)");
  return (
    <div className="prose prose-sm prose-slate max-w-none prose-p:my-2 prose-ul:my-2 prose-li:my-0.5">
      <Markdown
        remarkPlugins={[remarkGfm]}
        components={{
          a: ({ href, children }) => {
            const match = href?.match(/^#cite-(\d+)$/);
            if (!match) return <a href={href}>{children}</a>;
            return (
              <button
                type="button"
                onClick={() => onCite(Number(match[1]))}
                className="mx-0.5 inline-flex h-4 min-w-4 items-center justify-center rounded bg-brand-100 px-1 align-super text-[10px] font-semibold text-brand-700 no-underline hover:bg-brand-500 hover:text-white"
              >
                {match[1]}
              </button>
            );
          },
        }}
      >
        {linked}
      </Markdown>
    </div>
  );
}

export function CitationCard({
  c,
  active,
  onOpen,
  anchorId,
}: {
  c: Citation;
  active: boolean;
  onOpen: (docId: string) => void;
  anchorId?: string;
}) {
  const [open, setOpen] = useState(false);
  return (
    <li
      id={anchorId ?? `citation-${c.id}`}
      className={cn("rounded-lg border px-3 py-2.5 transition-colors", active ? "border-brand-500 bg-brand-50" : "border-slate-200")}
    >
      <div className="flex items-start gap-2">
        <span className="mt-0.5 flex h-5 min-w-5 items-center justify-center rounded bg-brand-100 text-[11px] font-semibold text-brand-700">
          {c.id}
        </span>
        <div className="min-w-0 flex-1">
          <button onClick={() => onOpen(c.doc_id)} className="text-left text-sm font-medium text-slate-900 hover:text-brand-600">
            {c.title}
          </button>
          <div className="text-xs text-slate-500">
            {c.section_path} · v{c.version} · effective {formatDate(c.effective_date)}
            {c.page ? ` · page ${c.page}` : ""}
          </div>
          {open && <p className="mt-2 whitespace-pre-wrap rounded bg-white p-2 text-xs text-slate-600 ring-1 ring-slate-200">{c.snippet}</p>}
        </div>
        <button onClick={() => setOpen((o) => !o)} className="text-slate-400 hover:text-slate-600" aria-label="Show source text">
          <ChevronDown className={cn("h-4 w-4 transition-transform", open && "rotate-180")} />
        </button>
      </div>
    </li>
  );
}

export function TraceView({ trace }: { trace: TraceStep[] }) {
  const describe = (t: TraceStep): ReactNode => {
    switch (t.step) {
      case "plan":
        return (
          <>
            Attempt {String(t.attempt)}: searched for{" "}
            {(t.search_queries as string[]).map((q) => (
              <code key={q} className="mx-0.5 rounded bg-slate-100 px-1 text-xs">
                {q}
              </code>
            ))}
          </>
        );
      case "retrieve": {
        const results = t.results as { title: string; section: string }[];
        return `Hybrid search returned ${results.length} passages (top: ${results[0]?.title ?? "none"} › ${results[0]?.section ?? ""})`;
      }
      case "grade":
        return t.sufficient
          ? `Grader kept ${String(t.kept)} of ${String(t.of ?? t.kept)} passages — enough to answer`
          : `Grader kept ${String(t.kept)} passages — not enough (${String(t.missing_info || "missing info")}), rewriting query`;
      case "generate":
        return t.found ? `Wrote answer citing passages ${(t.cited as number[]).join(", ")}` : "No answer found in the policies";
      case "verify":
        return t.grounded
          ? "Fact-check: every claim is supported by the sources"
          : `Fact-check failed (${(t.unsupported_claims as string[]).join("; ")}) — regenerating`;
      default:
        return t.step;
    }
  };
  return (
    <ol className="space-y-2">
      {trace.map((t, i) => (
        <li key={i} className="flex gap-3 text-sm">
          <span className="w-16 shrink-0 text-xs font-medium uppercase tracking-wide text-slate-400">{t.step}</span>
          <span className="text-slate-700">{describe(t)}</span>
        </li>
      ))}
    </ol>
  );
}
