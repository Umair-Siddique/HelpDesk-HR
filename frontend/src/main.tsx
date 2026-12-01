import { StrictMode, Suspense, lazy } from "react";
import { createRoot } from "react-dom/client";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import "./index.css";
import Layout from "./components/Layout";
import { ToastProvider } from "./components/toast";
import { CurrentUserProvider } from "./lib/currentUser";
import Dashboard from "./pages/Dashboard";
import Employees from "./pages/Employees";
import Allocations from "./pages/Allocations";
import Leave from "./pages/Leave";
import Expenses from "./pages/Expenses";
import OrgSetup from "./pages/OrgSetup";
import { Spinner } from "./components/ui";

// Markdown rendering libs are only needed on these pages; load them on demand.
const KnowledgeBase = lazy(() => import("./pages/KnowledgeBase"));
const Assistant = lazy(() => import("./pages/Assistant"));
const KnowledgeGraph = lazy(() => import("./pages/KnowledgeGraph"));

const queryClient = new QueryClient({
  defaultOptions: { queries: { staleTime: 30_000, refetchOnWindowFocus: false, retry: 1 } },
});

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <ToastProvider>
        <CurrentUserProvider>
          <BrowserRouter>
            <Routes>
              <Route element={<Layout />}>
                <Route index element={<Dashboard />} />
                <Route path="employees" element={<Employees />} />
                <Route path="allocations" element={<Allocations />} />
                <Route path="leave" element={<Leave />} />
                <Route path="expenses" element={<Expenses />} />
                <Route path="org" element={<OrgSetup />} />
                <Route
                  path="knowledge"
                  element={
                    <Suspense fallback={<Spinner />}>
                      <KnowledgeBase />
                    </Suspense>
                  }
                />
                <Route
                  path="graph"
                  element={
                    <Suspense fallback={<Spinner />}>
                      <KnowledgeGraph />
                    </Suspense>
                  }
                />
                <Route
                  path="assistant"
                  element={
                    <Suspense fallback={<Spinner />}>
                      <Assistant />
                    </Suspense>
                  }
                />
              </Route>
            </Routes>
          </BrowserRouter>
        </CurrentUserProvider>
      </ToastProvider>
    </QueryClientProvider>
  </StrictMode>,
);
