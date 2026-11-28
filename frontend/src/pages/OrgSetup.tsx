import { useState, type FormEvent, type ReactNode } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../lib/api";
import { useToast } from "../components/toast";
import { Button, Card, ErrorBanner, Input, PageHeader, Spinner } from "../components/ui";

function useCreate<T>(key: string, fn: (body: T) => Promise<unknown>, label: string) {
  const qc = useQueryClient();
  const toast = useToast();
  return useMutation({
    mutationFn: fn,
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: [key] });
      toast(`${label} added`);
    },
  });
}

function ListCard({ title, loading, children, form }: { title: string; loading: boolean; children: ReactNode; form: ReactNode }) {
  return (
    <Card title={title}>
      <div className="mb-4">{form}</div>
      {loading ? <Spinner /> : <ul className="max-h-[28rem] divide-y divide-slate-100 overflow-y-auto">{children}</ul>}
    </Card>
  );
}

function Roles() {
  const { data = [], isLoading } = useQuery({ queryKey: ["roles"], queryFn: api.roles });
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const create = useCreate("roles", api.createRole, "Role");
  const submit = (e: FormEvent) => {
    e.preventDefault();
    create.mutate({ role_name: name, description: description || null }, { onSuccess: () => (setName(""), setDescription("")) });
  };
  return (
    <ListCard
      title={`Roles (${data.length})`}
      loading={isLoading}
      form={
        <form onSubmit={submit} className="space-y-2">
          <Input required placeholder="Role name" value={name} onChange={(e) => setName(e.target.value)} />
          <Input placeholder="Description" value={description} onChange={(e) => setDescription(e.target.value)} />
          <ErrorBanner error={create.error} />
          <Button type="submit" size="sm" loading={create.isPending}>
            Add role
          </Button>
        </form>
      }
    >
      {data.map((r) => (
        <li key={r.role_id} className="py-2">
          <div className="text-sm font-medium text-slate-800">{r.role_name}</div>
          {r.description && <div className="text-xs text-slate-500">{r.description}</div>}
        </li>
      ))}
    </ListCard>
  );
}

function Shifts() {
  const { data = [], isLoading } = useQuery({ queryKey: ["shifts"], queryFn: api.shifts });
  const [name, setName] = useState("");
  const [start, setStart] = useState("09:00");
  const [end, setEnd] = useState("17:00");
  const create = useCreate("shifts", api.createShift, "Shift");
  const submit = (e: FormEvent) => {
    e.preventDefault();
    create.mutate({ shift_name: name, start_time: start, end_time: end }, { onSuccess: () => setName("") });
  };
  return (
    <ListCard
      title={`Shifts (${data.length})`}
      loading={isLoading}
      form={
        <form onSubmit={submit} className="space-y-2">
          <Input required placeholder="Shift name" value={name} onChange={(e) => setName(e.target.value)} />
          <div className="grid grid-cols-2 gap-2">
            <Input required type="time" value={start} onChange={(e) => setStart(e.target.value)} />
            <Input required type="time" value={end} onChange={(e) => setEnd(e.target.value)} />
          </div>
          <ErrorBanner error={create.error} />
          <Button type="submit" size="sm" loading={create.isPending}>
            Add shift
          </Button>
        </form>
      }
    >
      {data.map((s) => (
        <li key={s.shift_id} className="flex justify-between py-2 text-sm">
          <span className="font-medium text-slate-800">{s.shift_name}</span>
          <span className="tabular-nums text-slate-500">
            {s.start_time} – {s.end_time}
          </span>
        </li>
      ))}
    </ListCard>
  );
}

function Streams() {
  const { data = [], isLoading } = useQuery({ queryKey: ["streams"], queryFn: api.streams });
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const create = useCreate("streams", api.createStream, "Stream");
  const submit = (e: FormEvent) => {
    e.preventDefault();
    create.mutate({ stream_name: name, description: description || null }, { onSuccess: () => (setName(""), setDescription("")) });
  };
  return (
    <ListCard
      title={`Streams (${data.length})`}
      loading={isLoading}
      form={
        <form onSubmit={submit} className="space-y-2">
          <Input required placeholder="Stream name" value={name} onChange={(e) => setName(e.target.value)} />
          <Input placeholder="Description" value={description} onChange={(e) => setDescription(e.target.value)} />
          <ErrorBanner error={create.error} />
          <Button type="submit" size="sm" loading={create.isPending}>
            Add stream
          </Button>
        </form>
      }
    >
      {data.map((s) => (
        <li key={s.stream_id} className="py-2">
          <div className="text-sm font-medium text-slate-800">{s.stream_name}</div>
          {s.description && <div className="text-xs text-slate-500">{s.description}</div>}
        </li>
      ))}
    </ListCard>
  );
}

export default function OrgSetup() {
  return (
    <>
      <PageHeader title="Org Setup" subtitle="Roles, shifts and streams used for allocations" />
      <div className="grid gap-6 lg:grid-cols-3">
        <Roles />
        <Shifts />
        <Streams />
      </div>
    </>
  );
}
