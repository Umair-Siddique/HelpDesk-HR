import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "./api";
import type { Employee } from "./types";

/**
 * "Acting as" user. There is no login yet: this picks which employee the UI
 * acts on behalf of (default for forms, approver for decisions). In Phase 3 the
 * same identity is passed to the assistant so "my leave balance" works.
 */
interface CurrentUserValue {
  user: Employee | null;
  setUserId: (id: number) => void;
  employees: Employee[];
}

const CurrentUserContext = createContext<CurrentUserValue | null>(null);
const STORAGE_KEY = "hr-helpdesk:userId";

function readStoredId(): number | null {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw ? Number(raw) : null;
  } catch {
    return null;
  }
}

export function CurrentUserProvider({ children }: { children: ReactNode }) {
  const { data: employees = [] } = useQuery({ queryKey: ["employees", "all"], queryFn: () => api.employees() });
  const [userId, setUserIdState] = useState<number | null>(readStoredId);

  // Default to the first HR user so approvals work out of the box.
  useEffect(() => {
    if (employees.length && (userId === null || !employees.some((e) => e.employee_id === userId))) {
      setUserIdState((employees.find((e) => e.access_role === "hr") ?? employees[0]).employee_id);
    }
  }, [employees, userId]);

  const value = useMemo<CurrentUserValue>(
    () => ({
      user: employees.find((e) => e.employee_id === userId) ?? null,
      employees,
      setUserId: (id) => {
        setUserIdState(id);
        try {
          localStorage.setItem(STORAGE_KEY, String(id));
        } catch {
          /* storage unavailable */
        }
      },
    }),
    [employees, userId],
  );

  return <CurrentUserContext.Provider value={value}>{children}</CurrentUserContext.Provider>;
}

export function useCurrentUser() {
  const ctx = useContext(CurrentUserContext);
  if (!ctx) throw new Error("useCurrentUser must be used inside CurrentUserProvider");
  return ctx;
}
