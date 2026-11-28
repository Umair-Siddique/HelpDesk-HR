import { useQuery } from "@tanstack/react-query";
import { api } from "../lib/api";
import { formatDate, formatDays, titleCase } from "../lib/format";
import { Badge, Drawer, EmptyState, ErrorBanner, Spinner, StatusBadge } from "../components/ui";
import type { ReactNode } from "react";

const Detail = ({ label, children }: { label: string; children: ReactNode }) => (
  <div>
    <dt className="text-xs text-slate-500">{label}</dt>
    <dd className="mt-0.5 text-sm text-slate-900">{children ?? "—"}</dd>
  </div>
);

const SectionTitle = ({ children }: { children: ReactNode }) => (
  <h3 className="mb-3 text-xs font-semibold uppercase tracking-wide text-slate-500">{children}</h3>
);

export default function EmployeeDrawer({ employeeId, onClose }: { employeeId: number | null; onClose: () => void }) {
  const open = employeeId !== null;
  const id = employeeId ?? 0;
  const emp = useQuery({ queryKey: ["employees", id], queryFn: () => api.employee(id), enabled: open });
  const balances = useQuery({ queryKey: ["leave-balances", id], queryFn: () => api.leaveBalances(id), enabled: open });
  const history = useQuery({ queryKey: ["employees", id, "allocations"], queryFn: () => api.employeeAllocations(id), enabled: open });
  const requests = useQuery({
    queryKey: ["leave-requests", { employee_id: id }],
    queryFn: () => api.leaveRequests({ employee_id: id }),
    enabled: open,
  });

  const e = emp.data;
  return (
    <Drawer
      open={open}
      onClose={onClose}
      title={
        e ? (
          <div>
            <div className="text-lg font-semibold text-slate-900">{e.name}</div>
            <div className="text-sm text-slate-500">{e.email}</div>
          </div>
        ) : (
          "Employee"
        )
      }
    >
      <ErrorBanner error={emp.error} />
      {emp.isLoading && <Spinner />}
      {e && (
        <>
          <dl className="grid grid-cols-2 gap-4">
            <Detail label="Department">{e.department}</Detail>
            <Detail label="Joined">{formatDate(e.joining_date)}</Detail>
            <Detail label="Role">{e.role_name}</Detail>
            <Detail label="Stream · Shift">{e.stream_name ? `${e.stream_name} · ${e.shift_name}` : null}</Detail>
            <Detail label="Manager">{e.manager_name}</Detail>
            <Detail label="Type">
              <div className="flex gap-1">
                <Badge>{titleCase(e.employment_type)}</Badge>
                <Badge tone={e.access_role === "employee" ? "gray" : "blue"}>{titleCase(e.access_role)}</Badge>
              </div>
            </Detail>
          </dl>

          <section>
            <SectionTitle>Leave balance ({new Date().getFullYear()})</SectionTitle>
            {balances.data?.length ? (
              <div className="grid grid-cols-3 gap-3">
                {balances.data.map((b) => (
                  <div key={b.leave_type_id} className="rounded-lg border border-slate-200 p-3">
                    <div className="text-xs text-slate-500">{b.leave_type_name}</div>
                    <div className="mt-1 text-xl font-semibold text-slate-900">{b.available_days}</div>
                    <div className="text-xs text-slate-500">
                      of {b.entitled_days + b.carried_forward_days} · {b.used_days} used
                      {b.pending_days > 0 && ` · ${b.pending_days} pending`}
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <EmptyState>No leave balances for this year.</EmptyState>
            )}
          </section>

          <section>
            <SectionTitle>Allocation history</SectionTitle>
            {history.data?.length ? (
              <ol className="space-y-2">
                {history.data.map((a) => (
                  <li key={a.allocation_id} className="flex items-center justify-between rounded-lg border border-slate-200 px-3 py-2 text-sm">
                    <span>
                      {a.role_name} · {a.stream_name} · {a.shift_name}
                    </span>
                    <span className="whitespace-nowrap text-xs text-slate-500">
                      {formatDate(a.start_date)} → {a.end_date ? formatDate(a.end_date) : <Badge tone="green">Current</Badge>}
                    </span>
                  </li>
                ))}
              </ol>
            ) : (
              <EmptyState>Not allocated to any stream.</EmptyState>
            )}
          </section>

          <section>
            <SectionTitle>Leave requests</SectionTitle>
            {requests.data?.length ? (
              <ul className="divide-y divide-slate-100 rounded-lg border border-slate-200">
                {requests.data.slice(0, 8).map((r) => (
                  <li key={r.leave_request_id} className="flex items-center justify-between px-3 py-2 text-sm">
                    <div>
                      <div className="text-slate-900">
                        {r.leave_type_name} · {formatDays(r.days)}
                      </div>
                      <div className="text-xs text-slate-500">
                        {formatDate(r.start_date)} – {formatDate(r.end_date)}
                      </div>
                    </div>
                    <StatusBadge status={r.status} />
                  </li>
                ))}
              </ul>
            ) : (
              <EmptyState>No leave requests.</EmptyState>
            )}
          </section>
        </>
      )}
    </Drawer>
  );
}
