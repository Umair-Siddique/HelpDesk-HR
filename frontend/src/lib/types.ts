// Mirrors backend/app/schemas/*.py

export type AccessRole = "employee" | "manager" | "hr";
export type EmploymentType = "full_time" | "contract";

export interface Employee {
  employee_id: number;
  name: string;
  email: string | null;
  department: string | null;
  joining_date: string | null;
  manager_id: number | null;
  manager_name: string | null;
  access_role: AccessRole;
  employment_type: EmploymentType;
  role_id: number | null;
  role_name: string | null;
  shift_id: number | null;
  shift_name: string | null;
  stream_id: number | null;
  stream_name: string | null;
  allocation_start_date: string | null;
}

export interface EmployeeCreate {
  name: string;
  email: string;
  department: string;
  joining_date: string;
  manager_id: number | null;
  access_role: AccessRole;
  employment_type: EmploymentType;
}

export interface Role {
  role_id: number;
  role_name: string;
  description: string | null;
}

export interface Shift {
  shift_id: number;
  shift_name: string;
  start_time: string | null;
  end_time: string | null;
}

export interface Stream {
  stream_id: number;
  stream_name: string;
  description: string | null;
}

export interface AllocationCreate {
  employee_id: number;
  role_id: number;
  shift_id: number;
  stream_id: number;
  start_date: string;
}

export interface AllocationHistory {
  allocation_id: number;
  role_name: string;
  shift_name: string;
  stream_name: string;
  start_date: string;
  end_date: string | null;
}

export interface StreamMatrix {
  stream_id: number;
  stream_name: string;
  description: string | null;
  headcount: number;
  shifts: string[];
  rows: { role_name: string; cells: Record<string, { employee_id: number; name: string }[]> }[];
}

export interface DashboardSummary {
  headcount: number;
  allocated: number;
  unallocated: number;
  on_leave_today: number;
  pending_leave_requests: number;
  pending_expense_claims: number;
  pending_expense_amount: number;
  by_department: { name: string; count: number }[];
  by_stream: { stream_id: number; name: string; count: number }[];
}

export interface LeaveType {
  leave_type_id: number;
  code: string;
  name: string;
  annual_entitlement_days: number | null;
  max_carry_forward_days: number;
  requires_advance_notice: boolean;
  is_paid: boolean;
  description: string | null;
}

export interface LeaveBalance {
  leave_type_id: number;
  leave_type_code: string;
  leave_type_name: string;
  year: number;
  entitled_days: number;
  carried_forward_days: number;
  used_days: number;
  pending_days: number;
  available_days: number;
}

export type LeaveStatus = "pending" | "approved" | "rejected" | "cancelled";

export interface LeaveRequest {
  leave_request_id: number;
  employee_id: number;
  employee_name: string;
  leave_type_id: number;
  leave_type_name: string;
  start_date: string;
  end_date: string;
  days: number;
  reason: string | null;
  status: LeaveStatus;
  approver_id: number | null;
  approver_name: string | null;
  created_at: string | null;
  decided_at: string | null;
}

export interface LeaveRequestCreated extends LeaveRequest {
  policy_notes: string[];
}

export interface LeaveRequestCreate {
  employee_id: number;
  leave_type_id: number;
  start_date: string;
  end_date: string;
  reason: string | null;
}

export interface Holiday {
  holiday_id: number;
  holiday_date: string;
  name: string;
}

export const EXPENSE_CATEGORIES = [
  "travel",
  "accommodation",
  "meals",
  "equipment",
  "training",
  "internet",
  "other",
] as const;
export type ExpenseCategory = (typeof EXPENSE_CATEGORIES)[number];
export type ExpenseStatus = "submitted" | "approved" | "rejected" | "reimbursed";

export interface ExpenseClaim {
  expense_claim_id: number;
  employee_id: number;
  employee_name: string;
  category: ExpenseCategory;
  amount: number;
  currency: string;
  expense_date: string;
  description: string | null;
  status: ExpenseStatus;
  approver_id: number | null;
  submitted_at: string | null;
  decided_at: string | null;
}

export interface ExpenseClaimCreate {
  employee_id: number;
  category: ExpenseCategory;
  amount: number;
  expense_date: string;
  description: string | null;
}

export interface Decision {
  action: string;
  approver_id: number | null;
}

// ---- Policy knowledge base (Phase 2) ----

export interface PolicyDocument {
  doc_id: string;
  title: string;
  category: string;
  version: string;
  effective_date: string;
  status: "active" | "superseded" | string;
  owner: string;
  applies_to: string;
  keywords: string[];
  source: string;
  file_type: "md" | "pdf" | "txt" | string;
  chunks: number;
  indexed: boolean;
  size_bytes: number;
}

export interface PolicyDocumentDetail extends Omit<PolicyDocument, "chunks" | "indexed" | "size_bytes"> {
  content: string;
}

export interface ChunkMetadata {
  doc_id: string;
  title: string;
  category: string;
  version: string;
  effective_date: string;
  status: string;
  section: string;
  section_path: string;
  source: string;
  file_type: string;
  page: number;
}

export interface SearchResult {
  chunk_id: string;
  text: string;
  metadata: ChunkMetadata;
  vector_rank: number | null;
  vector_score: number | null;
  bm25_rank: number | null;
  bm25_score: number | null;
  rrf_score: number;
  rerank_score: number | null;
  matched_queries: string[];
}

export interface Citation {
  id: number;
  chunk_id: string;
  doc_id: string;
  title: string;
  section: string;
  section_path: string;
  version: string;
  effective_date: string;
  source: string;
  page: number | null;
  snippet: string;
}

export interface TraceStep {
  step: "plan" | "retrieve" | "grade" | "generate" | "verify";
  [key: string]: unknown;
}

export interface AskResponse {
  question: string;
  standalone_question: string;
  answer: string;
  found: boolean;
  grounded: boolean | null;
  citations: Citation[];
  attempts: number;
  trace: TraceStep[];
  latency_ms: number;
}

export interface IndexStatus {
  documents: number;
  chunks: number;
  collection: string;
  embedding_model: string;
  reranker: string | null;
  llm_model: string;
  llm_configured: boolean;
  last_ingested_at: string | null;
}

export interface IngestReport {
  added: string[];
  updated: string[];
  removed: string[];
  unchanged: string[];
  chunks_written: number;
  total_chunks: number;
  total_documents: number;
}

// ---------------------------------------------------------------------------
// HR Assistant (Phase 3)
// ---------------------------------------------------------------------------

export type ChatRoute = "policy" | "data" | "both" | "action" | "agent" | "graph" | "smalltalk" | "off_topic";

export interface ChatThread {
  thread_id: string;
  employee_id: number;
  title: string;
  created_at: string | null;
  updated_at: string | null;
}

export type ActionStatus =
  | "awaiting_approval"
  | "approved"
  | "declined"
  | "done"
  | "failed"
  | "needs_info"
  | "invalid"
  | "unsupported"
  | "expired";

export interface ChatAction {
  type: string;
  title: string;
  status: ActionStatus;
  message: string;
  fields: { label: string; value: string }[];
  notes: string[];
  record_id?: number | null;
}

export interface DataResult {
  sql: string | null;
  explanation: string;
  columns: string[];
  rows: (string | number | null)[][];
  row_count: number;
  truncated: boolean;
  error: string | null;
  attempts: number;
}

export interface TokenUsage {
  input_tokens: number;
  output_tokens: number;
  reasoning_tokens: number;
  total_tokens: number;
  cost_usd: number | null;
}

export interface ChatPayload {
  route: ChatRoute | null;
  standalone_question: string | null;
  trace: Record<string, unknown>[];
  usage?: TokenUsage;
  citations?: Citation[];
  policy?: { found: boolean; grounded: boolean | null; attempts: number };
  data?: DataResult;
  graph?: GraphResult;
  agent?: { steps: AgentStep[] };
  action?: ChatAction;
}

export interface GraphResult extends Omit<DataResult, "sql"> {
  cypher: string | null;
}

export interface AgentStep {
  tool: string;
  args: Record<string, unknown>;
  result: string;
}

export interface GraphStatus {
  enabled: boolean;
  fresh?: boolean;
  error?: string;
  nodes?: Record<string, number>;
  relationships?: Record<string, number>;
  built_at?: string | null;
}

export interface GraphNode {
  id: string;
  label: string;
  caption: string;
  props: Record<string, unknown>;
}

export interface GraphView {
  nodes: GraphNode[];
  links: { source: string; target: string; type: string }[];
}

export interface ChatMessage {
  message_id: number;
  thread_id: string;
  role: "user" | "assistant";
  content: string;
  route: ChatRoute | null;
  payload: ChatPayload | null;
  latency_ms: number | null;
  input_tokens: number | null;
  output_tokens: number | null;
  feedback: 1 | -1 | null;
  feedback_comment: string | null;
  created_at: string | null;
}

export interface StatusEvent {
  step: string;
  label: string;
  sql?: string;
}

export interface AssistantStatus {
  llm_configured: boolean;
  llm_model: string;
  step_models: Record<string, string>;
  reasoning_effort: string | null;
  embedding_model: string | null;
  sql_scoping: string;
}

export interface ChatStats {
  conversations: number;
  answers: number;
  by_route: Record<string, number>;
  avg_latency_ms: number | null;
  p95_latency_ms: number | null;
  avg_tokens: number | null;
  policy_answer_rate: number | null;
  grounded_rate: number | null;
  actions_completed: number;
  actions_declined: number;
  feedback_up: number;
  feedback_down: number;
  helpful_rate: number | null;
}

export interface LeaveViolation {
  employee_id: number;
  employee_name: string;
  leave_type_code: string;
  rule: string;
  severity: "violation" | "needs_approval";
  status: LeaveStatus;
  start_date: string;
  end_date: string;
  days: number;
  request_ids: number[];
  message: string;
}
