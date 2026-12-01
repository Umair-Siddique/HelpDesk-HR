import type {
  AskResponse,
  AssistantStatus,
  ChatMessage,
  ChatStats,
  ChatThread,
  GraphStatus,
  GraphView,
  IndexStatus,
  IngestReport,
  PolicyDocument,
  PolicyDocumentDetail,
  SearchResult,
  AllocationCreate,
  AllocationHistory,
  DashboardSummary,
  Decision,
  Employee,
  EmployeeCreate,
  ExpenseClaim,
  ExpenseClaimCreate,
  Holiday,
  LeaveBalance,
  LeaveRequest,
  LeaveRequestCreate,
  LeaveRequestCreated,
  LeaveType,
  LeaveViolation,
  Role,
  Shift,
  Stream,
  StreamMatrix,
} from "./types";

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

type Params = Record<string, string | number | null | undefined>;

function withParams(path: string, params?: Params): string {
  if (!params) return path;
  const qs = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== null && value !== "") qs.set(key, String(value));
  }
  const s = qs.toString();
  return s ? `${path}?${s}` : path;
}

async function toApiError(res: Response): Promise<ApiError> {
  let detail = res.statusText;
  try {
    const body = await res.json();
    if (typeof body.detail === "string") detail = body.detail;
    else if (Array.isArray(body.detail))
      detail = body.detail.map((d: { loc?: string[]; msg: string }) => `${d.loc?.at(-1) ?? ""}: ${d.msg}`).join("; ");
  } catch {
    /* non-JSON error body */
  }
  return new ApiError(res.status, detail);
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...init?.headers },
  });
  if (!res.ok) throw await toApiError(res);
  if (res.status === 204) return undefined as T;
  return res.json() as Promise<T>;
}

/**
 * POST that answers with Server-Sent Events (the assistant's streamed reply).
 * EventSource only supports GET, so this reads the response body stream directly.
 */
export async function streamSSE(
  path: string,
  body: unknown,
  onEvent: (event: string, data: unknown) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(`/api${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok || !res.body) throw await toApiError(res);
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    let end: number;
    while ((end = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      let event = "message";
      const data: string[] = [];
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
      }
      if (data.length) onEvent(event, JSON.parse(data.join("\n")));
    }
  }
}

const post = <T>(path: string, body: unknown) => request<T>(path, { method: "POST", body: JSON.stringify(body) });

export const api = {
  dashboard: () => request<DashboardSummary>("/dashboard/summary"),

  employees: (params?: { search?: string; department?: string; stream_id?: number | null }) =>
    request<Employee[]>(withParams("/employees", params)),
  employee: (id: number) => request<Employee>(`/employees/${id}`),
  departments: () => request<string[]>("/employees/departments"),
  createEmployee: (body: EmployeeCreate) => post<Employee>("/employees", body),
  employeeAllocations: (id: number) => request<AllocationHistory[]>(`/employees/${id}/allocations`),

  roles: () => request<Role[]>("/roles"),
  createRole: (body: Omit<Role, "role_id">) => post<Role>("/roles", body),
  shifts: () => request<Shift[]>("/shifts"),
  createShift: (body: Omit<Shift, "shift_id">) => post<Shift>("/shifts", body),
  streams: () => request<Stream[]>("/streams"),
  createStream: (body: Omit<Stream, "stream_id">) => post<Stream>("/streams", body),
  streamMatrix: (id: number) => request<StreamMatrix>(`/streams/${id}/matrix`),

  allocate: (body: AllocationCreate) => post<Employee>("/allocations", body),

  leaveViolations: (params?: { manager_id?: number; employee_id?: number }) =>
    request<LeaveViolation[]>(withParams("/leave/violations", params)),
  leaveTypes: () => request<LeaveType[]>("/leave/types"),
  leaveBalances: (employeeId: number, year?: number) =>
    request<LeaveBalance[]>(withParams(`/employees/${employeeId}/leave-balances`, { year })),
  leaveRequests: (params?: { status?: string; employee_id?: number }) =>
    request<LeaveRequest[]>(withParams("/leave/requests", params)),
  applyLeave: (body: LeaveRequestCreate) => post<LeaveRequestCreated>("/leave/requests", body),
  decideLeave: (id: number, body: Decision) => post<LeaveRequest>(`/leave/requests/${id}/decision`, body),
  holidays: (year?: number) => request<Holiday[]>(withParams("/holidays", { year })),

  expenses: (params?: { status?: string; category?: string; employee_id?: number }) =>
    request<ExpenseClaim[]>(withParams("/expenses", params)),
  submitExpense: (body: ExpenseClaimCreate) => post<ExpenseClaim>("/expenses", body),
  decideExpense: (id: number, body: Decision) => post<ExpenseClaim>(`/expenses/${id}/decision`, body),

  policyStatus: () => request<IndexStatus>("/policies/status"),
  policies: () => request<PolicyDocument[]>("/policies"),
  policy: (docId: string) => request<PolicyDocumentDetail>(`/policies/${docId}`),
  policyFileUrl: (docId: string) => `/api/policies/${docId}/file`,
  searchPolicies: (body: { query: string; k?: number; include_superseded?: boolean }) =>
    post<SearchResult[]>("/policies/search", body),
  askPolicy: (body: { question: string; history?: { role: "user" | "assistant"; content: string }[] }) =>
    post<AskResponse>("/policies/ask", body),
  reindexPolicies: (force = false) => post<IngestReport>("/policies/reindex", { force }),

  assistantStatus: () => request<AssistantStatus>("/chat/status"),
  chatStats: () => request<ChatStats>("/chat/stats"),
  chatThreads: (employeeId: number) => request<ChatThread[]>(withParams("/chat/threads", { employee_id: employeeId })),
  createChatThread: (employeeId: number) => post<ChatThread>("/chat/threads", { employee_id: employeeId }),
  deleteChatThread: (threadId: string, employeeId: number) =>
    request<void>(withParams(`/chat/threads/${threadId}`, { employee_id: employeeId }), { method: "DELETE" }),
  chatMessages: (threadId: string, employeeId: number) =>
    request<ChatMessage[]>(withParams(`/chat/threads/${threadId}/messages`, { employee_id: employeeId })),
  graphStatus: () => request<GraphStatus>("/graph/status"),
  graphRebuild: () => post<{ rebuilt: boolean; nodes: Record<string, number> }>("/graph/rebuild", {}),
  graphExplore: (params: { viewer_id: number; employee_id?: number; doc_id?: string }) =>
    request<GraphView>(withParams("/graph/explore", params)),
  chatFeedback: (messageId: number, body: { employee_id: number; rating: 1 | -1 | null }) =>
    post<ChatMessage>(`/chat/messages/${messageId}/feedback`, body),
};
