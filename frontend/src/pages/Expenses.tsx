import { useState, type FormEvent } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Plus } from "lucide-react";
import { api } from "../lib/api";
import { useCurrentUser } from "../lib/currentUser";
import { formatDate, formatMoney, titleCase, todayISO } from "../lib/format";
import { EXPENSE_CATEGORIES, type ExpenseCategory, type ExpenseClaim } from "../lib/types";
import { useToast } from "../components/toast";
import {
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
  StatusBadge,
  Table,
  Td,
  Textarea,
} from "../components/ui";

const NEXT_ACTIONS: Record<ExpenseClaim["status"], { action: string; label: string; variant: "success" | "danger" | "secondary" }[]> = {
  submitted: [
    { action: "approve", label: "Approve", variant: "success" },
    { action: "reject", label: "Reject", variant: "danger" },
  ],
  approved: [{ action: "reimburse", label: "Mark reimbursed", variant: "secondary" }],
  rejected: [],
  reimbursed: [],
};

function SubmitClaimModal({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { user, employees } = useCurrentUser();
  const qc = useQueryClient();
  const toast = useToast();
  const [employeeId, setEmployeeId] = useState<string>("");
  const [category, setCategory] = useState<ExpenseCategory>("travel");
  const [amount, setAmount] = useState("");
  const [expenseDate, setExpenseDate] = useState(todayISO());
  const [description, setDescription] = useState("");

  const mutation = useMutation({
    mutationFn: api.submitExpense,
    onSuccess: (c) => {
      qc.invalidateQueries({ queryKey: ["expenses"] });
      qc.invalidateQueries({ queryKey: ["dashboard"] });
      toast(`Claim of ${formatMoney(c.amount)} submitted`);
      setAmount("");
      setDescription("");
      onClose();
    },
  });

  const submit = (e: FormEvent) => {
    e.preventDefault();
    mutation.mutate({
      employee_id: Number(employeeId || user?.employee_id),
      category,
      amount: Number(amount),
      expense_date: expenseDate,
      description: description || null,
    });
  };

  return (
    <Modal open={open} onClose={onClose} title="Submit expense claim">
      <form onSubmit={submit} className="space-y-4">
        <div className="grid gap-4 sm:grid-cols-2">
          <Field label="Employee">
            <Select value={employeeId || user?.employee_id || ""} onChange={(e) => setEmployeeId(e.target.value)}>
              {employees.map((e) => (
                <option key={e.employee_id} value={e.employee_id}>
                  {e.name}
                </option>
              ))}
            </Select>
          </Field>
          <Field label="Category">
            <Select value={category} onChange={(e) => setCategory(e.target.value as ExpenseCategory)}>
              {EXPENSE_CATEGORIES.map((c) => (
                <option key={c} value={c}>
                  {titleCase(c)}
                </option>
              ))}
            </Select>
          </Field>
          <Field label="Amount (INR)">
            <Input required type="number" min="1" step="0.01" value={amount} onChange={(e) => setAmount(e.target.value)} />
          </Field>
          <Field label="Expense date">
            <Input required type="date" max={todayISO()} value={expenseDate} onChange={(e) => setExpenseDate(e.target.value)} />
          </Field>
        </div>
        <Field label="Description">
          <Textarea value={description} onChange={(e) => setDescription(e.target.value)} placeholder="e.g. Cab fares for client meeting" />
        </Field>
        <ErrorBanner error={mutation.error} />
        <div className="flex justify-end gap-2">
          <Button type="button" variant="secondary" onClick={onClose}>
            Cancel
          </Button>
          <Button type="submit" loading={mutation.isPending}>
            Submit claim
          </Button>
        </div>
      </form>
    </Modal>
  );
}

export default function Expenses() {
  const { user } = useCurrentUser();
  const qc = useQueryClient();
  const toast = useToast();
  const [status, setStatus] = useState("");
  const [category, setCategory] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const { data, isLoading, error } = useQuery({
    queryKey: ["expenses", { status, category }],
    queryFn: () => api.expenses({ status, category }),
  });
  const decide = useMutation({
    mutationFn: ({ id, action }: { id: number; action: string }) =>
      api.decideExpense(id, { action, approver_id: user?.employee_id ?? null }),
    onSuccess: (c) => {
      qc.invalidateQueries({ queryKey: ["expenses"] });
      qc.invalidateQueries({ queryKey: ["dashboard"] });
      toast(`Claim #${c.expense_claim_id} ${c.status}`);
    },
    onError: (e) => toast(e.message, "error"),
  });
  const canDecide = user?.access_role === "hr" || user?.access_role === "manager";
  const total = data?.reduce((sum, c) => sum + c.amount, 0) ?? 0;

  return (
    <>
      <PageHeader
        title="Expenses"
        subtitle="Travel and expense reimbursement claims"
        actions={
          <Button onClick={() => setSubmitting(true)}>
            <Plus className="h-4 w-4" /> Submit claim
          </Button>
        }
      />
      <Card>
        <div className="mb-4 flex flex-wrap items-center gap-3">
          <Select value={status} onChange={(e) => setStatus(e.target.value)} className="w-44">
            <option value="">All statuses</option>
            {["submitted", "approved", "reimbursed", "rejected"].map((s) => (
              <option key={s} value={s}>
                {titleCase(s)}
              </option>
            ))}
          </Select>
          <Select value={category} onChange={(e) => setCategory(e.target.value)} className="w-44">
            <option value="">All categories</option>
            {EXPENSE_CATEGORIES.map((c) => (
              <option key={c} value={c}>
                {titleCase(c)}
              </option>
            ))}
          </Select>
          {data && (
            <span className="ml-auto text-sm text-slate-500">
              {data.length} claims · <span className="font-medium text-slate-800">{formatMoney(total)}</span>
            </span>
          )}
        </div>
        <ErrorBanner error={error} />
        {isLoading ? (
          <Spinner />
        ) : !data?.length ? (
          <EmptyState>No claims match these filters.</EmptyState>
        ) : (
          <Table head={["#", "Employee", "Category", "Description", "Date", "Amount", "Status", ""]}>
            {data.map((c) => (
              <tr key={c.expense_claim_id}>
                <Td className="text-slate-500">{c.expense_claim_id}</Td>
                <Td className="font-medium text-slate-900">{c.employee_name}</Td>
                <Td>{titleCase(c.category)}</Td>
                <Td className="max-w-[16rem] truncate text-slate-600">{c.description}</Td>
                <Td className="whitespace-nowrap">{formatDate(c.expense_date)}</Td>
                <Td className="whitespace-nowrap text-right font-medium tabular-nums">{formatMoney(c.amount, c.currency)}</Td>
                <Td>
                  <StatusBadge status={c.status} />
                </Td>
                <Td>
                  {canDecide && (
                    <div className="flex justify-end gap-1.5">
                      {NEXT_ACTIONS[c.status].map((a) => (
                        <Button key={a.action} size="sm" variant={a.variant} onClick={() => decide.mutate({ id: c.expense_claim_id, action: a.action })}>
                          {a.label}
                        </Button>
                      ))}
                    </div>
                  )}
                </Td>
              </tr>
            ))}
          </Table>
        )}
      </Card>
      <SubmitClaimModal open={submitting} onClose={() => setSubmitting(false)} />
    </>
  );
}
