import { NavLink, Outlet } from "react-router-dom";
import {
  BookOpen,
  Bot,
  Building2,
  CalendarDays,
  LayoutDashboard,
  Network,
  Receipt,
  Shuffle,
  Users,
} from "lucide-react";
import { useCurrentUser } from "../lib/currentUser";
import { cn } from "./ui";

const NAV = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard, end: true },
  { to: "/employees", label: "Employees", icon: Users },
  { to: "/allocations", label: "Allocations", icon: Shuffle },
  { to: "/leave", label: "Leave", icon: CalendarDays },
  { to: "/expenses", label: "Expenses", icon: Receipt },
  { to: "/org", label: "Org Setup", icon: Building2 },
  { to: "/knowledge", label: "Knowledge Base", icon: BookOpen },
  { to: "/graph", label: "Knowledge Graph", icon: Network },
  { to: "/assistant", label: "HR Assistant", icon: Bot, badge: "AI" },
];

function UserSwitcher() {
  const { user, employees, setUserId } = useCurrentUser();
  const groups = [
    { label: "HR", items: employees.filter((e) => e.access_role === "hr") },
    { label: "Managers", items: employees.filter((e) => e.access_role === "manager") },
    { label: "Employees", items: employees.filter((e) => e.access_role === "employee") },
  ];
  return (
    <div className="flex items-center gap-2">
      <span className="hidden text-xs text-slate-500 sm:inline">Acting as</span>
      <select
        value={user?.employee_id ?? ""}
        onChange={(e) => setUserId(Number(e.target.value))}
        className="max-w-[16rem] rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-sm focus:border-brand-500 focus:outline-none"
      >
        {groups.map((g) => (
          <optgroup key={g.label} label={g.label}>
            {g.items.map((e) => (
              <option key={e.employee_id} value={e.employee_id}>
                {e.name} — {e.role_name ?? e.department}
              </option>
            ))}
          </optgroup>
        ))}
      </select>
    </div>
  );
}

export default function Layout() {
  return (
    <div className="flex min-h-screen">
      <aside className="sticky top-0 hidden h-screen w-60 shrink-0 flex-col bg-slate-900 text-slate-300 md:flex">
        <div className="flex items-center gap-2.5 px-5 py-5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-brand-500 text-sm font-bold text-white">HR</div>
          <div>
            <div className="text-sm font-semibold text-white">HR Helpdesk</div>
            <div className="text-xs text-slate-400">ABC Corporation</div>
          </div>
        </div>
        <nav className="flex-1 space-y-0.5 px-3">
          {NAV.map(({ to, label, icon: Icon, end, badge }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              className={({ isActive }) =>
                cn(
                  "flex items-center gap-3 rounded-lg px-3 py-2 text-sm transition-colors",
                  isActive ? "bg-slate-800 text-white" : "hover:bg-slate-800/60 hover:text-white",
                )
              }
            >
              <Icon className="h-4 w-4" />
              <span className="flex-1">{label}</span>
              {badge && <span className="rounded bg-slate-700 px-1.5 py-0.5 text-[10px] uppercase text-slate-300">{badge}</span>}
            </NavLink>
          ))}
        </nav>
        <div className="px-5 py-4 text-xs text-slate-500">v1.0 · all phases complete</div>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex items-center justify-between gap-4 border-b border-slate-200 bg-white/90 px-4 py-3 backdrop-blur sm:px-8">
          <nav className="flex gap-1 overflow-x-auto md:hidden">
            {NAV.map(({ to, icon: Icon, end, label }) => (
              <NavLink
                key={to}
                to={to}
                end={end}
                aria-label={label}
                className={({ isActive }) => cn("rounded-lg p-2", isActive ? "bg-slate-100 text-slate-900" : "text-slate-500")}
              >
                <Icon className="h-4 w-4" />
              </NavLink>
            ))}
          </nav>
          <div className="hidden md:block" />
          <UserSwitcher />
        </header>
        <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-8 sm:px-8">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
