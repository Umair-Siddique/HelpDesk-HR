import { useMemo, useState, type FormEvent } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../lib/api";
import { formatDate, todayISO } from "../lib/format";
import { useToast } from "../components/toast";
import { Button, Card, EmptyState, ErrorBanner, Field, Input, PageHeader, Select } from "../components/ui";

export default function Allocations() {
  const qc = useQueryClient();
  const toast = useToast();
  const { data: employees = [] } = useQuery({ queryKey: ["employees", "all"], queryFn: () => api.employees() });
  const { data: roles = [] } = useQuery({ queryKey: ["roles"], queryFn: api.roles });
  const { data: shifts = [] } = useQuery({ queryKey: ["shifts"], queryFn: api.shifts });
  const { data: streams = [] } = useQuery({ queryKey: ["streams"], queryFn: api.streams });

  const [employeeId, setEmployeeId] = useState("");
  const [roleId, setRoleId] = useState("");
  const [shiftId, setShiftId] = useState("");
  const [streamId, setStreamId] = useState("");
  const [startDate, setStartDate] = useState(todayISO());

  const employee = useMemo(() => employees.find((e) => e.employee_id === Number(employeeId)), [employees, employeeId]);
  const unallocated = employees.filter((e) => !e.stream_id);

  const selectEmployee = (id: string) => {
    setEmployeeId(id);
    const e = employees.find((x) => x.employee_id === Number(id));
    // Pre-fill with the current allocation so a shift move is a one-field change.
    setRoleId(e?.role_id ? String(e.role_id) : "");
    setShiftId(e?.shift_id ? String(e.shift_id) : "");
    setStreamId(e?.stream_id ? String(e.stream_id) : "");
  };

  const mutation = useMutation({
    mutationFn: api.allocate,
    onSuccess: (e) => {
      qc.invalidateQueries({ queryKey: ["employees"] });
      qc.invalidateQueries({ queryKey: ["streams"] });
      qc.invalidateQueries({ queryKey: ["dashboard"] });
      toast(`${e.name} → ${e.stream_name} · ${e.shift_name}`);
    },
  });

  const submit = (ev: FormEvent) => {
    ev.preventDefault();
    mutation.mutate({
      employee_id: Number(employeeId),
      role_id: Number(roleId),
      shift_id: Number(shiftId),
      stream_id: Number(streamId),
      start_date: startDate,
    });
  };

  return (
    <>
      <PageHeader title="Allocations" subtitle="Assign or move employees between roles, streams and shifts" />
      <div className="grid gap-6 lg:grid-cols-[1fr_22rem]">
        <Card title="Assign employee">
          <form onSubmit={submit} className="space-y-4">
            <Field label="Employee">
              <Select required value={employeeId} onChange={(e) => selectEmployee(e.target.value)}>
                <option value="">Select an employee…</option>
                {employees.map((e) => (
                  <option key={e.employee_id} value={e.employee_id}>
                    {e.name} — {e.department}
                  </option>
                ))}
              </Select>
            </Field>
            {employee && (
              <div className="rounded-lg bg-slate-50 px-3 py-2 text-sm text-slate-600">
                {employee.stream_name ? (
                  <>
                    Currently <b>{employee.role_name}</b> in <b>{employee.stream_name}</b> on the <b>{employee.shift_name}</b> shift since{" "}
                    {formatDate(employee.allocation_start_date)}. The current allocation will be closed the day before the new start date.
                  </>
                ) : (
                  "Not currently allocated."
                )}
              </div>
            )}
            <div className="grid gap-4 sm:grid-cols-2">
              <Field label="Role">
                <Select required value={roleId} onChange={(e) => setRoleId(e.target.value)}>
                  <option value="">Select…</option>
                  {roles.map((r) => (
                    <option key={r.role_id} value={r.role_id}>
                      {r.role_name}
                    </option>
                  ))}
                </Select>
              </Field>
              <Field label="Stream">
                <Select required value={streamId} onChange={(e) => setStreamId(e.target.value)}>
                  <option value="">Select…</option>
                  {streams.map((s) => (
                    <option key={s.stream_id} value={s.stream_id}>
                      {s.stream_name}
                    </option>
                  ))}
                </Select>
              </Field>
              <Field label="Shift">
                <Select required value={shiftId} onChange={(e) => setShiftId(e.target.value)}>
                  <option value="">Select…</option>
                  {shifts.map((s) => (
                    <option key={s.shift_id} value={s.shift_id}>
                      {s.shift_name} ({s.start_time}–{s.end_time})
                    </option>
                  ))}
                </Select>
              </Field>
              <Field label="Start date">
                <Input required type="date" value={startDate} onChange={(e) => setStartDate(e.target.value)} />
              </Field>
            </div>
            <ErrorBanner error={mutation.error} />
            <div className="flex justify-end">
              <Button type="submit" loading={mutation.isPending}>
                Save allocation
              </Button>
            </div>
          </form>
        </Card>

        <Card title={`Unallocated (${unallocated.length})`}>
          {unallocated.length ? (
            <ul className="divide-y divide-slate-100">
              {unallocated.map((e) => (
                <li key={e.employee_id}>
                  <button onClick={() => selectEmployee(String(e.employee_id))} className="flex w-full items-center justify-between py-2 text-left text-sm hover:text-brand-600">
                    <span>{e.name}</span>
                    <span className="text-xs text-slate-500">{e.department}</span>
                  </button>
                </li>
              ))}
            </ul>
          ) : (
            <EmptyState>Everyone is allocated.</EmptyState>
          )}
        </Card>
      </div>
    </>
  );
}
