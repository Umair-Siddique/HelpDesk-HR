import { useEffect, useState, type FormEvent } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Info } from "lucide-react";
import { api } from "../lib/api";
import { useCurrentUser } from "../lib/currentUser";
import { formatDate, formatDays } from "../lib/format";
import type { LeaveRequestCreated } from "../lib/types";
import { useToast } from "../components/toast";
import {
  Badge,
  Button,
  Card,
  EmptyState,
  ErrorBanner,
  Field,
  Input,
  PageHeader,
  Select,
  Spinner,
  StatusBadge,
  Table,
  Tabs,
  Td,
  Textarea,
} from "../components/ui";

type Tab = "requests" | "apply" | "checks" | "holidays";
const STATUSES = ["pending", "approved", "rejected", "cancelled", ""] as const;

function useInvalidateLeave() {
  const qc = useQueryClient();
  return () => {
    qc.invalidateQueries({ queryKey: ["leave-requests"] });
    qc.invalidateQueries({ queryKey: ["leave-balances"] });
    qc.invalidateQueries({ queryKey: ["dashboard"] });
  };
}

function Requests() {
  const { user } = useCurrentUser();
  const toast = useToast();
  const invalidate = useInvalidateLeave();
  const [status, setStatus] = useState<(typeof STATUSES)[number]>("pending");
  const { data, isLoading, error } = useQuery({
    queryKey: ["leave-requests", { status }],
    queryFn: () => api.leaveRequests({ status: status || undefined }),
  });
  const decide = useMutation({
    mutationFn: ({ id, action }: { id: number; action: string }) =>
      api.decideLeave(id, { action, approver_id: user?.employee_id ?? null }),
    onSuccess: (r) => {
      invalidate();
      toast(`${r.employee_name}'s leave ${r.status}`);
    },
    onError: (e) => toast(e.message, "error"),
  });
  const canDecide = user?.access_role === "hr" || user?.access_role === "manager";

  return (
    <Card
      title="Leave requests"
      actions={
        <Tabs
          value={status}
          onChange={setStatus}
          options={STATUSES.map((s) => ({ value: s, label: s ? s[0].toUpperCase() + s.slice(1) : "All" }))}
        />
      }
    >
      <ErrorBanner error={error} />
      {isLoading ? (
        <Spinner />
      ) : !data?.length ? (
        <EmptyState>No {status} leave requests.</EmptyState>
      ) : (
        <Table head={["Employee", "Type", "Dates", "Days", "Reason", "Status", ""]}>
          {data.map((r) => (
            <tr key={r.leave_request_id}>
              <Td className="font-medium text-slate-900">{r.employee_name}</Td>
              <Td>{r.leave_type_name}</Td>
              <Td className="whitespace-nowrap">
                {formatDate(r.start_date)} – {formatDate(r.end_date)}
              </Td>
              <Td>{r.days}</Td>
              <Td className="max-w-[14rem] truncate text-slate-600">{r.reason}</Td>
              <Td>
                <StatusBadge status={r.status} />
                {r.approver_name && <div className="mt-0.5 text-xs text-slate-500">by {r.approver_name}</div>}
              </Td>
              <Td>
                {r.status === "pending" && canDecide && (
                  <div className="flex justify-end gap-1.5">
                    <Button size="sm" variant="success" onClick={() => decide.mutate({ id: r.leave_request_id, action: "approve" })}>
                      Approve
                    </Button>
                    <Button size="sm" variant="danger" onClick={() => decide.mutate({ id: r.leave_request_id, action: "reject" })}>
                      Reject
                    </Button>
                  </div>
                )}
              </Td>
            </tr>
          ))}
        </Table>
      )}
      {!canDecide && <p className="mt-3 text-xs text-slate-500">Switch “Acting as” to a manager or HR user to approve requests.</p>}
    </Card>
  );
}

function Apply() {
  const { user, employees } = useCurrentUser();
  const toast = useToast();
  const invalidate = useInvalidateLeave();
  const [employeeId, setEmployeeId] = useState<number | null>(null);
  const [leaveTypeId, setLeaveTypeId] = useState("");
  const [startDate, setStartDate] = useState("");
  const [endDate, setEndDate] = useState("");
  const [reason, setReason] = useState("");
  const [created, setCreated] = useState<LeaveRequestCreated | null>(null);

  useEffect(() => {
    if (employeeId === null && user) setEmployeeId(user.employee_id);
  }, [user, employeeId]);

  const { data: types = [] } = useQuery({ queryKey: ["leave-types"], queryFn: api.leaveTypes });
  const balances = useQuery({
    queryKey: ["leave-balances", employeeId],
    queryFn: () => api.leaveBalances(employeeId!),
    enabled: employeeId !== null,
  });

  const mutation = useMutation({
    mutationFn: api.applyLeave,
    onSuccess: (r) => {
      invalidate();
      setCreated(r);
      toast(`Leave request submitted (${formatDays(r.days)})`);
      setStartDate("");
      setEndDate("");
      setReason("");
    },
  });

  const submit = (e: FormEvent) => {
    e.preventDefault();
    setCreated(null);
    mutation.mutate({
      employee_id: employeeId!,
      leave_type_id: Number(leaveTypeId),
      start_date: startDate,
      end_date: endDate || startDate,
      reason: reason || null,
    });
  };
  const selectedType = types.find((t) => t.leave_type_id === Number(leaveTypeId));

  return (
    <div className="grid gap-6 lg:grid-cols-[1fr_20rem]">
      <Card title="Apply for leave">
        <form onSubmit={submit} className="space-y-4">
          <div className="grid gap-4 sm:grid-cols-2">
            <Field label="Employee">
              <Select required value={employeeId ?? ""} onChange={(e) => setEmployeeId(Number(e.target.value))}>
                {employees.map((e) => (
                  <option key={e.employee_id} value={e.employee_id}>
                    {e.name}
                  </option>
                ))}
              </Select>
            </Field>
            <Field label="Leave type" hint={selectedType?.description}>
              <Select required value={leaveTypeId} onChange={(e) => setLeaveTypeId(e.target.value)}>
                <option value="">Select…</option>
                {types.map((t) => (
                  <option key={t.leave_type_id} value={t.leave_type_id}>
                    {t.name}
                  </option>
                ))}
              </Select>
            </Field>
            <Field label="From">
              <Input required type="date" value={startDate} onChange={(e) => setStartDate(e.target.value)} />
            </Field>
            <Field label="To" hint="Weekends and public holidays are not counted">
              <Input type="date" min={startDate} value={endDate} onChange={(e) => setEndDate(e.target.value)} />
            </Field>
          </div>
          <Field label="Reason (optional)">
            <Textarea value={reason} onChange={(e) => setReason(e.target.value)} />
          </Field>
          <ErrorBanner error={mutation.error} />
          {created && created.policy_notes.length > 0 && (
            <div className="flex gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-800">
              <Info className="mt-0.5 h-4 w-4 shrink-0" />
              <ul>
                {created.policy_notes.map((n) => (
                  <li key={n}>{n}</li>
                ))}
              </ul>
            </div>
          )}
          <div className="flex justify-end">
            <Button type="submit" loading={mutation.isPending} disabled={employeeId === null}>
              Submit request
            </Button>
          </div>
        </form>
      </Card>

      <Card title="Available balance">
        {balances.isLoading ? (
          <Spinner />
        ) : balances.data?.length ? (
          <ul className="space-y-3">
            {balances.data.map((b) => (
              <li key={b.leave_type_id} className="flex items-center justify-between">
                <div>
                  <div className="text-sm font-medium text-slate-800">{b.leave_type_name}</div>
                  <div className="text-xs text-slate-500">
                    {b.used_days} used{b.pending_days > 0 && ` · ${b.pending_days} pending`}
                    {b.carried_forward_days > 0 && ` · ${b.carried_forward_days} carried fwd`}
                  </div>
                </div>
                <div className="text-right">
                  <div className="text-lg font-semibold text-slate-900">{b.available_days}</div>
                  <div className="text-xs text-slate-500">of {b.entitled_days + b.carried_forward_days}</div>
                </div>
              </li>
            ))}
          </ul>
        ) : (
          <EmptyState>No balances for this year.</EmptyState>
        )}
      </Card>
    </div>
  );
}

function PolicyChecks() {
  const { user } = useCurrentUser();
  // Managers see their team, employees see themselves, HR sees everyone.
  const params =
    user?.access_role === "manager"
      ? { manager_id: user.employee_id }
      : user?.access_role === "employee"
        ? { employee_id: user.employee_id }
        : undefined;
  const { data, isLoading, error } = useQuery({
    queryKey: ["leave-requests", "violations", params],
    queryFn: () => api.leaveViolations(params),
    enabled: !!user,
  });

  return (
    <Card title="Leave that breaks the Leave Policy (pending and approved)">
      <ErrorBanner error={error} />
      {isLoading && <Spinner />}
      {data && data.length === 0 && <EmptyState>No policy violations found.</EmptyState>}
      {data && data.length > 0 && (
        <Table head={["Employee", "Leave", "Dates", "Days", "Status", "Problem"]}>
          {data.map((v) => (
            <tr key={`${v.rule}-${v.request_ids.join("-")}`}>
              <Td>{v.employee_name}</Td>
              <Td>{v.leave_type_code}</Td>
              <Td>
                {formatDate(v.start_date)} – {formatDate(v.end_date)}
              </Td>
              <Td>{v.days}</Td>
              <Td>
                <StatusBadge status={v.status} />
              </Td>
              <Td>
                <Badge tone={v.severity === "violation" ? "red" : "amber"}>
                  {v.severity === "violation" ? "Violation" : "Needs approval"}
                </Badge>
                <div className="mt-1 text-xs text-slate-600">
                  {v.message} (request #{v.request_ids.join(", #")})
                </div>
              </Td>
            </tr>
          ))}
        </Table>
      )}
    </Card>
  );
}

function Holidays() {
  const year = new Date().getFullYear();
  const { data, isLoading } = useQuery({ queryKey: ["holidays", year], queryFn: () => api.holidays(year) });
  return (
    <Card title={`Public holidays ${year}`}>
      {isLoading ? (
        <Spinner />
      ) : !data?.length ? (
        <EmptyState>No holidays published for {year}.</EmptyState>
      ) : (
        <ul className="grid gap-2 sm:grid-cols-2">
          {data.map((h) => (
            <li key={h.holiday_id} className="flex justify-between rounded-lg border border-slate-200 px-3 py-2 text-sm">
              <span className="font-medium text-slate-800">{h.name}</span>
              <span className="text-slate-500">
                {new Date(`${h.holiday_date}T00:00:00`).toLocaleDateString("en-GB", { weekday: "short", day: "2-digit", month: "short" })}
              </span>
            </li>
          ))}
        </ul>
      )}
    </Card>
  );
}

export default function Leave() {
  const [tab, setTab] = useState<Tab>("requests");
  return (
    <>
      <PageHeader
        title="Leave"
        subtitle="Requests, approvals, balances and the holiday calendar"
        actions={
          <Tabs
            value={tab}
            onChange={setTab}
            options={[
              { value: "requests", label: "Requests" },
              { value: "apply", label: "Apply" },
              { value: "checks", label: "Policy checks" },
              { value: "holidays", label: "Holidays" },
            ]}
          />
        }
      />
      {tab === "requests" && <Requests />}
      {tab === "apply" && <Apply />}
      {tab === "checks" && <PolicyChecks />}
      {tab === "holidays" && <Holidays />}
    </>
  );
}
