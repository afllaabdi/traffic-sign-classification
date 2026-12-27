"use client";

import { useEffect, useState } from "react";
import { usePathname } from "next/navigation";
import { Menu } from "lucide-react";
import { Sidebar } from "@/components/sidebar";
import { useBackendStatus } from "@/hooks/use-backend-status";

const ROUTE_META: Record<
  string,
  { label: string; title: string; description: string }
> = {
  "/": {
    label: "Overview",
    title: "Overview",
    description:
      "Project health, model performance, and dataset summary at a glance.",
  },
  "/recognition-studio": {
    label: "Recognition Studio",
    title: "Recognition Studio",
    description:
      "Upload a traffic sign and inspect predictions with hybrid OOD diagnostics.",
  },
  "/model-analytics": {
    label: "Model Analytics",
    title: "Model Analytics",
    description:
      "Compare four experiments through metrics, training curves, and confusion matrices.",
  },
  "/dataset-explorer": {
    label: "Dataset Explorer",
    title: "Dataset Explorer",
    description:
      "Understand class balance, data splits, and the preprocessing pipeline.",
  },
};

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname() || "/";
  const status = useBackendStatus();
  const [menuOpen, setMenuOpen] = useState(false);

  useEffect(() => {
    setMenuOpen(false);
  }, [pathname]);

  useEffect(() => {
    if (!menuOpen) return;

    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";

    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        setMenuOpen(false);
      }
    }

    window.addEventListener("keydown", handleKeyDown);
    return () => {
      document.body.style.overflow = previousOverflow;
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [menuOpen]);

  const meta = ROUTE_META[pathname] ?? ROUTE_META["/"];

  const online = status.state === "online";
  const checking = status.state === "checking";
  const statusLabel = online
    ? "API connected"
    : checking
      ? "Checking API"
      : "API offline";
  const statusDot = online
    ? "bg-success"
    : checking
      ? "bg-warning animate-pulse"
      : "bg-danger";

  return (
    <div className="min-h-screen bg-canvas">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-[100] focus:rounded-lg focus:bg-ink focus:px-4 focus:py-2 focus:text-sm focus:text-white"
      >
        Skip to content
      </a>

      <Sidebar
        open={menuOpen}
        onClose={() => setMenuOpen(false)}
        status={status}
        activePath={pathname}
      />

      {menuOpen && (
        <button
          type="button"
          aria-label="Close navigation menu"
          onClick={() => setMenuOpen(false)}
          className="fixed inset-0 z-40 bg-ink/60 lg:hidden"
        />
      )}

      <div className="min-w-0 lg:pl-[264px]">
        <header className="sticky top-0 z-30 border-b border-line/80 bg-canvas/95 backdrop-blur-sm">
          <div className="mx-auto flex w-full max-w-[1440px] items-center justify-between gap-4 px-4 py-4 sm:px-6 xl:px-10">
            <div className="flex min-w-0 items-center gap-3">
              <button
                type="button"
                onClick={() => setMenuOpen(true)}
                aria-label="Open navigation menu"
                className="inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-lg border border-line bg-white text-ink transition hover:border-ink/20 lg:hidden"
              >
                <Menu size={19} />
              </button>
              <div className="min-w-0">
                <nav
                  aria-label="Breadcrumb"
                  className="text-[10px] font-semibold uppercase tracking-[0.16em] text-muted"
                >
                  <span className="hidden sm:inline">Workspace</span>
                  <span className="mx-1.5 hidden text-line sm:inline">/</span>
                  <span className="text-ink/60">{meta.label}</span>
                </nav>
                <h1 className="mt-0.5 truncate text-lg font-semibold tracking-tight sm:text-2xl">
                  {meta.title}
                </h1>
                <p className="mt-0.5 hidden text-xs text-muted md:block">
                  {meta.description}
                </p>
              </div>
            </div>

            <div
              aria-live="polite"
              className="inline-flex shrink-0 items-center gap-2 rounded-full border border-line bg-white px-3 py-1.5 text-[11px] font-medium text-muted shadow-sm"
            >
              <span className={`h-1.5 w-1.5 rounded-full ${statusDot}`} />
              <span className="sm:hidden">
                {online ? "Online" : checking ? "Checking" : "Offline"}
              </span>
              <span className="hidden sm:inline">{statusLabel}</span>
            </div>
          </div>
        </header>

        <main
          id="main-content"
          className="mx-auto w-full min-w-0 max-w-[1440px] px-4 py-6 sm:px-6 sm:py-8 xl:px-10"
        >
          {children}
        </main>

        <footer className="mx-auto flex w-full max-w-[1440px] flex-wrap items-center justify-between gap-2 px-4 pb-6 pt-2 text-[11px] text-muted sm:px-6 xl:px-10">
          <span>SIGNIFY · Traffic Sign Intelligence</span>
          <span>Hybrid OOD Detection · App v1.0.0</span>
        </footer>
      </div>
    </div>
  );
}
