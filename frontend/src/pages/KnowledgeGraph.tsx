import { useEffect, useMemo, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import ForceGraph2D, { type ForceGraphMethods } from "react-force-graph-2d";
import { MessageSquareText, RefreshCw } from "lucide-react";
import { api } from "../lib/api";
import { useCurrentUser } from "../lib/currentUser";
import { formatDate, titleCase } from "../lib/format";
import type { GraphNode } from "../lib/types";
import { useToast } from "../components/toast";
import { Badge, Button, Card, EmptyState, ErrorBanner, PageHeader, Select, Spinner, Tabs } from "../components/ui";

const COLORS: Record<string, string> = {
  Employee: "#2f6fd6",
  LeaveRequest: "#d97706",
  LeaveType: "#f59e0b",
  Rule: "#dc2626",
  Section: "#64748b",
  Policy: "#059669",
  Shift: "#0d9488",
  Stream: "#4f46e5",
  Role: "#0891b2",
  ExpenseCategory: "#db2777",
  EmploymentType: "#78716c",
};

const QUESTIONS: Record<string, string[]> = {
  employee: [
    "Which rules apply to the shift I work, and which policy defines them?",
    "Have any of my leave requests broken a leave rule?",
  ],
  manager: [
    "Has anyone in my team broken a leave rule, and which policy section says so?",
    "Which rules apply to my team members on the Night shift?",
  ],
  hr: [
    "Which employees have broken a leave rule, and which policy section says so?",
    "Which policies are related to the Leave Policy, and which older policy did it replace?",
  ],
};

type FGNode = GraphNode & { x?: number; y?: number };

function Explorer() {
  const { user, employees } = useCurrentUser();
  const [mode, setMode] = useState<"person" | "policy">("person");
  const [personId, setPersonId] = useState<number | null>(null);
  const [docId, setDocId] = useState("leave-policy");
  const [selected, setSelected] = useState<FGNode | null>(null);
  const box = useRef<HTMLDivElement>(null);
  const fg = useRef<ForceGraphMethods | undefined>(undefined);
  const [width, setWidth] = useState(800);

  useEffect(() => {
    if (!box.current) return;
    const ro = new ResizeObserver(([entry]) => setWidth(Math.floor(entry.contentRect.width)));
    ro.observe(box.current);
    return () => ro.disconnect();
  }, []);
  useEffect(() => {
    setPersonId(user?.employee_id ?? null);
    setSelected(null);
  }, [user?.employee_id]);

  // HR can explore anyone, managers themselves and their team, employees themselves.
  const people = useMemo(() => {
    if (!user) return [];
    if (user.access_role === "hr") return employees;
    if (user.access_role === "manager") return employees.filter((e) => e.employee_id === user.employee_id || e.manager_id === user.employee_id);
    return employees.filter((e) => e.employee_id === user.employee_id);
  }, [user, employees]);
  const { data: policies = [] } = useQuery({ queryKey: ["policies"], queryFn: api.policies });

  const view = useQuery({
    queryKey: ["graph", "explore", user?.employee_id, mode, personId, docId],
    queryFn: () =>
      api.graphExplore(
        mode === "person"
          ? { viewer_id: user!.employee_id, employee_id: personId ?? user!.employee_id }
          : { viewer_id: user!.employee_id, doc_id: docId },
      ),
    enabled: !!user,
  });
  const data = useMemo(
    () => ({
      nodes: (view.data?.nodes ?? []).map((n) => ({ ...n })),
      links: (view.data?.links ?? []).map((l) => ({ ...l })),
    }),
    [view.data],
  );
  const labels = useMemo(() => [...new Set(data.nodes.map((n) => n.label))], [data]);
  // Spread a large team out so names don't overlap; onEngineStop then fits it in the box.
  useEffect(() => {
    const charge = fg.current?.d3Force("charge");
    if (charge && typeof charge.strength === "function") {
      charge.strength(-140);
      fg.current?.d3ReheatSimulation();
    }
  }, [data]);

  return (
    <Card
      title="Explore the graph"
      actions={
        <Tabs
          value={mode}
          onChange={(v) => {
            setMode(v);
            setSelected(null);
          }}
          options={[
            { value: "person", label: "Person" },
            { value: "policy", label: "Policy" },
          ]}
        />
      }
    >
      <div className="mb-3 flex flex-wrap items-center gap-3">
        {mode === "person" ? (
          <Select
            className="max-w-xs"
            value={personId ?? ""}
            onChange={(e) => {
              setPersonId(Number(e.target.value));
              setSelected(null);
            }}
          >
            {people.map((e) => (
              <option key={e.employee_id} value={e.employee_id}>
                {e.name}
                {e.employee_id === user?.employee_id ? " (you)" : ""}
              </option>
            ))}
          </Select>
        ) : (
          <Select
            className="max-w-xs"
            value={docId}
            onChange={(e) => {
              setDocId(e.target.value);
              setSelected(null);
            }}
          >
            {policies.map((p) => (
              <option key={p.doc_id} value={p.doc_id}>
                {p.title}
              </option>
            ))}
          </Select>
        )}
        <div className="flex flex-wrap gap-x-3 gap-y-1 text-xs text-slate-600">
          {labels.map((l) => (
            <span key={l} className="inline-flex items-center gap-1">
              <span className="h-2.5 w-2.5 rounded-full" style={{ background: COLORS[l] ?? "#94a3b8" }} />
              {titleCase(l.replace(/([a-z])([A-Z])/g, "$1 $2"))}
            </span>
          ))}
        </div>
      </div>
      <ErrorBanner error={view.error} />
      <div className="grid gap-4 lg:grid-cols-[1fr_18rem]">
        <div ref={box} className="relative h-[520px] overflow-hidden rounded-lg border border-slate-200 bg-slate-50">
          {view.isLoading && <Spinner label="Loading the graph…" />}
          {view.data && data.nodes.length === 0 && <EmptyState>Nothing to show here.</EmptyState>}
          {view.data && data.nodes.length > 0 && (
            <ForceGraph2D
              graphData={data}
              width={width}
              height={520}
              nodeId="id"
              nodeLabel={(n) => `${(n as FGNode).label}: ${(n as FGNode).caption}`}
              linkLabel={(l) => (l as { type: string }).type}
              linkDirectionalArrowLength={3}
              linkDirectionalArrowRelPos={1}
              linkColor={() => "#cbd5e1"}
              ref={fg as never}
              cooldownTicks={120}
              onEngineStop={() => fg.current?.zoomToFit(400, 30)}
              onNodeClick={(n) => setSelected(n as FGNode)}
              nodeCanvasObject={(node, ctx, scale) => {
                const n = node as FGNode;
                const r = n.label === "Employee" || n.label === "Policy" ? 6 : 4;
                ctx.beginPath();
                ctx.arc(n.x ?? 0, n.y ?? 0, r, 0, 2 * Math.PI);
                ctx.fillStyle = COLORS[n.label] ?? "#94a3b8";
                ctx.fill();
                if (selected?.id === n.id) {
                  ctx.lineWidth = 2 / scale;
                  ctx.strokeStyle = "#0f172a";
                  ctx.stroke();
                }
                if (scale > 1.6 || n.label === "Employee" || n.label === "Policy") {
                  const text = n.caption.length > 28 ? `${n.caption.slice(0, 27)}…` : n.caption;
                  ctx.font = `${11 / scale}px Inter, sans-serif`;
                  ctx.fillStyle = "#1e293b";
                  ctx.textAlign = "center";
                  ctx.fillText(text, n.x ?? 0, (n.y ?? 0) + r + 9 / scale);
                }
              }}
            />
          )}
        </div>
        <div className="rounded-lg border border-slate-200 p-3 text-sm">
          {selected ? (
            <>
              <Badge tone="blue">{selected.label}</Badge>
              <p className="mt-2 font-medium text-slate-900">{selected.caption}</p>
              <dl className="mt-2 space-y-1 text-xs">
                {Object.entries(selected.props)
                  .filter(([, v]) => v !== null && v !== "")
                  .map(([k, v]) => (
                    <div key={k}>
                      <dt className="text-slate-500">{titleCase(k)}</dt>
                      <dd className="break-words text-slate-800">{String(v)}</dd>
                    </div>
                  ))}
              </dl>
            </>
          ) : (
            <p className="text-slate-500">
              Click a node to see its details. Drag to move, scroll to zoom. Leave records follow your access: you see your own, managers
              see their team's, HR sees everyone's.
            </p>
          )}
        </div>
      </div>
    </Card>
  );
}

export default function KnowledgeGraph() {
  const qc = useQueryClient();
  const toast = useToast();
  const { user } = useCurrentUser();
  const status = useQuery({ queryKey: ["graph", "status"], queryFn: api.graphStatus });
  const rebuild = useMutation({
    mutationFn: api.graphRebuild,
    onSuccess: () => {
      toast("Knowledge graph rebuilt");
      qc.invalidateQueries({ queryKey: ["graph"] });
    },
    onError: (e) => toast(e.message, "error"),
  });
  const s = status.data;

  return (
    <>
      <PageHeader
        title="Knowledge Graph"
        subtitle="HR records linked to the policy rules that govern them, stored in Neo4j"
        actions={
          user?.access_role === "hr" &&
          s?.enabled && (
            <Button variant="secondary" loading={rebuild.isPending} onClick={() => rebuild.mutate()}>
              <RefreshCw className="h-4 w-4" /> Rebuild
            </Button>
          )
        }
      />
      <ErrorBanner error={status.error} />
      {status.isLoading && <Spinner />}
      {s && !s.enabled && (
        <Card>
          <p className="text-sm text-slate-700">
            The knowledge graph is turned off. Start Neo4j and set <code>NEO4J_URI</code>, <code>NEO4J_USER</code> and{" "}
            <code>NEO4J_PASSWORD</code> in <code>.env</code> (see the README), then restart the backend.
          </p>
        </Card>
      )}
      {s?.error && <ErrorBanner error={new Error(s.error)} />}
      {s?.enabled && s.nodes && (
        <div className="space-y-6">
          <Card
            title="What is in the graph"
            actions={
              <span className="text-xs text-slate-500">
                {s.built_at && `Built ${formatDate(s.built_at)} · `}
                {s.fresh ? "up to date" : "updates on the next question"}
              </span>
            }
          >
            <div className="grid gap-6 lg:grid-cols-2">
              <div>
                <h3 className="mb-2 text-xs font-medium uppercase tracking-wide text-slate-500">Nodes</h3>
                <div className="flex flex-wrap gap-2">
                  {Object.entries(s.nodes).map(([k, v]) => (
                    <span key={k} className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-2.5 py-1 text-sm">
                      <span className="h-2.5 w-2.5 rounded-full" style={{ background: COLORS[k] ?? "#94a3b8" }} />
                      {k} <b className="tabular-nums">{v}</b>
                    </span>
                  ))}
                </div>
              </div>
              <div>
                <h3 className="mb-2 text-xs font-medium uppercase tracking-wide text-slate-500">Relationships</h3>
                <div className="flex flex-wrap gap-2">
                  {Object.entries(s.relationships ?? {}).map(([k, v]) => (
                    <span key={k} className="rounded-lg border border-slate-200 px-2.5 py-1 font-mono text-xs">
                      {k} <b className="tabular-nums">{v}</b>
                    </span>
                  ))}
                </div>
              </div>
            </div>
            <p className="mt-4 text-xs text-slate-500">
              Rules come from two places: limits the app enforces, and rules extracted once from the 19 policies by an AI model (each one
              quoted word for word and checked against the policy text). Leave records that break a rule are linked to it.
            </p>
          </Card>
          <Explorer />
          <Card title="Ask the knowledge graph">
            <div className="flex flex-col gap-2">
              {(QUESTIONS[user?.access_role ?? "employee"] ?? []).map((q) => (
                <Link
                  key={q}
                  to={`/assistant?ask=${encodeURIComponent(q)}`}
                  className="inline-flex items-center gap-2 rounded-lg border border-slate-200 px-3 py-2 text-sm text-slate-700 hover:border-brand-500 hover:bg-brand-50"
                >
                  <MessageSquareText className="h-4 w-4 text-slate-400" /> {q}
                </Link>
              ))}
            </div>
          </Card>
        </div>
      )}
    </>
  );
}
