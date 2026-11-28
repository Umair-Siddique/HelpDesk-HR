import { useState, type FormEvent } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Plus, Search } from "lucide-react";
import { api } from "../lib/api";
import type { AccessRole, EmployeeCreate, EmploymentType } from "../lib/types";
import { formatDate, todayISO } from "../lib/format";
import { useToast } from "../components/toast";
import {
  Badge,
  Button,
  Card,
  EmptyState,
  ErrorBanner,
  Field,
  Input,
  Modal,
  PageHeader,
  Select,
  Spinner,
  Table,
  Td,
} from "../components/ui";
import EmployeeDrawer from "./EmployeeDrawer";

const emptyForm: EmployeeCreate = {
  name: "",
  email: "",
  department: "",
  joining_date: todayISO(),
  manager_id: null,
  access_role: "employee",
  employment_type: "full_time",
};

function AddEmployeeModal({ open, onClose }: { open: boolean; onClose: () => void }) {
  const qc = useQueryClient();
  const toast = useToast();
  const [form, setForm] = useState<EmployeeCreate>(emptyForm);
  const { data: departments = [] } = useQuery({ queryKey: ["departments"], queryFn: api.departments });
  const { data: employees = [] } = useQuery({ queryKey: ["employees", "all"], queryFn: () => api.employees() });
  const managers = employees.filter((e) => e.access_role !== "employee");

  const mutation = useMutation({
    mutationFn: api.createEmployee,
    onSuccess: (emp) => {
      qc.invalidateQueries({ queryKey: ["employees"] });
      qc.invalidateQueries({ queryKey: ["dashboard"] });
      qc.invalidateQueries({ queryKey: ["departments"] });
      toast(`${emp.name} added`);
      setForm(emptyForm);
      onClose();
    },
  });

  const submit = (e: FormEvent) => {
    e.preventDefault();
    mutation.mutate(form);
  };
  const set = <K extends keyof EmployeeCreate>(key: K, value: EmployeeCreate[K]) => setForm((f) => ({ ...f, [key]: value }));

  return (
    <Modal open={open} onClose={onClose} title="Add employee">
      <form onSubmit={submit} className="space-y-4">
        <div className="grid gap-4 sm:grid-cols-2">
          <Field label="Full name">
            <Input required value={form.name} onChange={(e) => set("name", e.target.value)} />
          </Field>
          <Field label="Work email">
            <Input required type="email" value={form.email} onChange={(e) => set("email", e.target.value)} />
          </Field>
          <Field label="Department">
            <Input required list="departments" value={form.department} onChange={(e) => set("department", e.target.value)} />
            <datalist id="departments">
              {departments.map((d) => (
                <option key={d} value={d} />
              ))}
            </datalist>
          </Field>
          <Field label="Joining date">
            <Input required type="date" value={form.joining_date} onChange={(e) => set("joining_date", e.target.value)} />
          </Field>
          <Field label="Reports to">
            <Select value={form.manager_id ?? ""} onChange={(e) => set("manager_id", e.target.value ? Number(e.target.value) : null)}>
              <option value="">— None —</option>
              {managers.map((m) => (
                <option key={m.employee_id} value={m.employee_id}>
                  {m.name} ({m.department})
                </option>
              ))}
            </Select>
          </Field>
          <Field label="Access role">
            <Select value={form.access_role} onChange={(e) => set("access_role", e.target.value as AccessRole)}>
              <option value="employee">Employee</option>
              <option value="manager">Manager</option>
              <option value="hr">HR</option>
            </Select>
          </Field>
          <Field label="Employment type">
            <Select value={form.employment_type} onChange={(e) => set("employment_type", e.target.value as EmploymentType)}>
              <option value="full_time">Full-time</option>
              <option value="contract">Contract</option>
            </Select>
          </Field>
        </div>
        <ErrorBanner error={mutation.error} />
        <div className="flex justify-end gap-2">
          <Button type="button" variant="secondary" onClick={onClose}>
            Cancel
          </Button>
          <Button type="submit" loading={mutation.isPending}>
            Add employee
          </Button>
        </div>
      </form>
    </Modal>
  );
}

export default function Employees() {
  const [search, setSearch] = useState("");
  const [department, setDepartment] = useState("");
  const [streamId, setStreamId] = useState("");
  const [adding, setAdding] = useState(false);
  const [selected, setSelected] = useState<number | null>(null);

  const { data: departments = [] } = useQuery({ queryKey: ["departments"], queryFn: api.departments });
  const { data: streams = [] } = useQuery({ queryKey: ["streams"], queryFn: api.streams });
  const { data, isLoading, error } = useQuery({
    queryKey: ["employees", { search, department, streamId }],
    queryFn: () => api.employees({ search, department, stream_id: streamId ? Number(streamId) : null }),
    placeholderData: (prev) => prev,
  });

  return (
    <>
      <PageHeader
        title="Employees"
        subtitle="Directory with current role, stream and shift"
        actions={
          <Button onClick={() => setAdding(true)}>
            <Plus className="h-4 w-4" /> Add employee
          </Button>
        }
      />
      <Card>
        <div className="mb-4 grid gap-3 sm:grid-cols-[1fr_12rem_12rem]">
          <div className="relative">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
            <Input placeholder="Search name or email" value={search} onChange={(e) => setSearch(e.target.value)} className="pl-9" />
          </div>
          <Select value={department} onChange={(e) => setDepartment(e.target.value)}>
            <option value="">All departments</option>
            {departments.map((d) => (
              <option key={d}>{d}</option>
            ))}
          </Select>
          <Select value={streamId} onChange={(e) => setStreamId(e.target.value)}>
            <option value="">All streams</option>
            {streams.map((s) => (
              <option key={s.stream_id} value={s.stream_id}>
                {s.stream_name}
              </option>
            ))}
          </Select>
        </div>
        <ErrorBanner error={error} />
        {isLoading ? (
          <Spinner />
        ) : !data?.length ? (
          <EmptyState>No employees match these filters.</EmptyState>
        ) : (
          <>
            <Table head={["Name", "Department", "Role", "Stream / Shift", "Manager", "Joined", ""]}>
              {data.map((e) => (
                <tr key={e.employee_id} onClick={() => setSelected(e.employee_id)} className="cursor-pointer hover:bg-slate-50">
                  <Td>
                    <div className="font-medium text-slate-900">{e.name}</div>
                    <div className="text-xs text-slate-500">{e.email}</div>
                  </Td>
                  <Td>{e.department}</Td>
                  <Td>{e.role_name ?? <span className="text-slate-400">Unallocated</span>}</Td>
                  <Td>{e.stream_name ? `${e.stream_name} · ${e.shift_name}` : <span className="text-slate-400">—</span>}</Td>
                  <Td>{e.manager_name ?? <span className="text-slate-400">—</span>}</Td>
                  <Td className="whitespace-nowrap">{formatDate(e.joining_date)}</Td>
                  <Td>
                    <div className="flex gap-1">
                      {e.access_role !== "employee" && <Badge tone={e.access_role === "hr" ? "violet" : "blue"}>{e.access_role === "hr" ? "HR" : "Manager"}</Badge>}
                      {e.employment_type === "contract" && <Badge tone="amber">Contract</Badge>}
                    </div>
                  </Td>
                </tr>
              ))}
            </Table>
            <p className="mt-3 text-xs text-slate-500">{data.length} employees</p>
          </>
        )}
      </Card>
      <AddEmployeeModal open={adding} onClose={() => setAdding(false)} />
      <EmployeeDrawer employeeId={selected} onClose={() => setSelected(null)} />
    </>
  );
}
