import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { CalendarClock, Receipt, UserCheck, Users, UserX } from "lucide-react";
import { Link } from "react-router-dom";
import type { ReactNode } from "react";
import { api } from "../lib/api";
import { formatMoney } from "../lib/format";
import { Card, EmptyState, ErrorBanner, PageHeader, Spinner, Tabs } from "../components/ui";

function Kpi({ label, value, hint, icon }: { label: string; value: ReactNode; hint?: string; icon: ReactNode }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium uppercase tracking-wide text-slate-500">{label}</span>
        <span className="text-slate-400">{icon}</span>
      </div>
      <div className="mt-2 text-2xl font-semibold text-slate-900">{value}</div>
      {hint && <div className="mt-0.5 text-xs text-slate-500">{hint}</div>}
    </div>
  );
}

function BarList({ items }: { items: { name: string; count: number }[] }) {
  const max = Math.max(1, ...items.map((i) => i.count));
  return (
    <ul className="space-y-2.5">
      {items.map((i) => (
        <li key={i.name}>
          <div className="mb-1 flex justify-between text-sm">
            <span className="text-slate-700">{i.name}</span>
            <span className="font-medium tabular-nums text-slate-900">{i.count}</span>
          </div>
          <div className="h-2 rounded-full bg-slate-100">
            <div className="h-2 rounded-full bg-brand-500" style={{ width: `${(i.count / max) * 100}%` }} />
          </div>
        </li>
      ))}
    </ul>
  );
}

function StreamView() {
  const { data: streams = [] } = useQuery({ queryKey: ["streams"], queryFn: api.streams });
  const [selected, setSelected] = useState<string>("");
  const streamId = Number(selected || streams[0]?.stream_id || 0);
  const matrix = useQuery({
    queryKey: ["streams", streamId, "matrix"],
    queryFn: () => api.streamMatrix(streamId),
    enabled: streamId > 0,
  });

  return (
    <Card
      title="Stream allocation (role × shift)"
      actions={
        streams.length > 0 && (
          <Tabs
            value={String(streamId)}
            onChange={setSelected}
            options={streams.map((s) => ({ value: String(s.stream_id), label: s.stream_name }))}
          />
        )
      }
    >
      {matrix.isLoading && <Spinner />}
      <ErrorBanner error={matrix.error} />
      {matrix.data &&
        (matrix.data.rows.length === 0 ? (
          <EmptyState>No one is allocated to this stream yet.</EmptyState>
        ) : (
          <>
            <p className="mb-3 text-sm text-slate-500">
              {matrix.data.description} · <span className="font-medium text-slate-700">{matrix.data.headcount} people</span>
            </p>
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-sm">
                <thead>
                  <tr>
                    <th className="sticky left-0 bg-white px-3 py-2 text-left text-xs font-medium uppercase tracking-wide text-slate-500">Role</th>
                    {matrix.data.shifts.map((s) => (
                      <th key={s} className="whitespace-nowrap px-3 py-2 text-left text-xs font-medium uppercase tracking-wide text-slate-500">
                        {s}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {matrix.data.rows.map((row) => (
                    <tr key={row.role_name} className="border-t border-slate-100 align-top">
                      <td className="sticky left-0 whitespace-nowrap bg-white px-3 py-2.5 font-medium text-slate-800">{row.role_name}</td>
                      {matrix.data.shifts.map((s) => (
                        <td key={s} className="px-3 py-2.5">
                          {row.cells[s]?.length ? (
                            <div className="flex flex-wrap gap-1">
                              {row.cells[s].map((e) => (
                                <span key={e.employee_id} className="whitespace-nowrap rounded-md bg-slate-100 px-1.5 py-0.5 text-xs text-slate-700">
                                  {e.name}
                                </span>
                              ))}
                            </div>
                          ) : (
                            <span className="text-slate-300">—</span>
                          )}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        ))}
    </Card>
  );
}

const ROUTE_NAMES: Record<string, string> = {
  policy: "Policy questions",
  data: "HR data questions",
  both: "Policy + data",
  action: "Actions (leave, expenses)",
  smalltalk: "Greetings",
  off_topic: "Off-topic",
};

function Stat({ label, value, hint }: { label: string; value: ReactNode; hint?: string }) {
  return (
    <div>
      <div className="text-xs text-slate-500">{label}</div>
      <div className="mt-0.5 text-xl font-semibold tabular-nums text-slate-900">{value}</div>
      {hint && <div className="text-xs text-slate-400">{hint}</div>}
    </div>
  );
}

function AssistantInsights() {
  const { data } = useQuery({ queryKey: ["chat", "stats"], queryFn: api.chatStats });
  if (!data) return null;
  const pct = (v: number | null) => (v === null ? "—" : `${Math.round(v * 100)}%`);
  return (
    <Card
      title="HR Assistant usage"
      actions={
        <Link to="/assistant" className="text-xs font-medium text-brand-600 hover:text-brand-700">
          Open assistant →
        </Link>
      }
    >
      {data.answers === 0 ? (
        <EmptyState>No assistant conversations yet. Usage, answer quality and response times will appear here.</EmptyState>
      ) : (
        <div className="grid gap-6 lg:grid-cols-[3fr_2fr]">
          <div className="grid grid-cols-2 gap-5 sm:grid-cols-3">
            <Stat label="Questions answered" value={data.answers} hint={`${data.conversations} conversations`} />
            <Stat
              label="Avg response time"
              value={data.avg_latency_ms === null ? "—" : `${(data.avg_latency_ms / 1000).toFixed(1)} s`}
              hint={data.p95_latency_ms === null ? undefined : `p95 ${(data.p95_latency_ms / 1000).toFixed(1)} s`}
            />
            <Stat label="Rated helpful" value={pct(data.helpful_rate)} hint={`${data.feedback_up} 👍 · ${data.feedback_down} 👎`} />
            <Stat label="Policy answers found" value={pct(data.policy_answer_rate)} hint="answered from the policies" />
            <Stat label="Verified answers" value={pct(data.grounded_rate)} hint="passed the fact-check" />
            <Stat
              label="Requests completed"
              value={data.actions_completed}
              hint={data.avg_tokens === null ? undefined : `~${data.avg_tokens.toLocaleString()} tokens per answer`}
            />
          </div>
          <BarList items={Object.entries(data.by_route).map(([k, v]) => ({ name: ROUTE_NAMES[k] ?? k, count: v }))} />
        </div>
      )}
    </Card>
  );
}

export default function Dashboard() {
  const { data, isLoading, error } = useQuery({ queryKey: ["dashboard"], queryFn: api.dashboard });

  return (
    <>
      <PageHeader title="Dashboard" subtitle="Workforce overview and pending HR actions" />
      <ErrorBanner error={error} />
      {isLoading && <Spinner />}
      {data && (
        <div className="space-y-6">
          <div className="grid grid-cols-2 gap-4 lg:grid-cols-5">
            <Kpi label="Headcount" value={data.headcount} icon={<Users className="h-4 w-4" />} />
            <Kpi label="Allocated" value={data.allocated} hint={`${data.unallocated} corporate / unallocated`} icon={<UserCheck className="h-4 w-4" />} />
            <Kpi label="On leave today" value={data.on_leave_today} icon={<UserX className="h-4 w-4" />} />
            <Kpi label="Pending leave" value={data.pending_leave_requests} hint="awaiting approval" icon={<CalendarClock className="h-4 w-4" />} />
            <Kpi
              label="Pending claims"
              value={data.pending_expense_claims}
              hint={formatMoney(data.pending_expense_amount)}
              icon={<Receipt className="h-4 w-4" />}
            />
          </div>
          <div className="grid gap-6 lg:grid-cols-2">
            <Card title="Headcount by department">
              <BarList items={data.by_department} />
            </Card>
            <Card title="Allocated headcount by stream">
              <BarList items={data.by_stream} />
            </Card>
          </div>
          <StreamView />
          <AssistantInsights />
        </div>
      )}
    </>
  );
}
