"use client";

import Link from "next/link";
import {
  Database,
  LayoutDashboard,
  LineChart,
  ScanLine,
  Signpost,
  X,
} from "lucide-react";
import type { BackendStatus } from "@/hooks/use-backend-status";

const NAV_ITEMS = [
  { href: "/", label: "Overview", icon: LayoutDashboard },
  { href: "/recognition-studio", label: "Recognition Studio", icon: ScanLine },
  { href: "/model-analytics", label: "Model Analytics", icon: LineChart },
  { href: "/dataset-explorer", label: "Dataset Explorer", icon: Database },
];

type SidebarProps = {
  open: boolean;
  onClose: () => void;
  status: BackendStatus;
  activePath: string;
};

export function Sidebar({ open, onClose, status, activePath }: SidebarProps) {
  const online = status.state === "online";
  const checking = status.state === "checking";

  const apiLabel = online ? "Connected" : checking ? "Checking..." : "Offline";
  const dotClass = online
    ? "bg-emerald-400"
    : checking
      ? "bg-warning animate-pulse"
      : "bg-red-400";

  const modelLabel = online
    ? status.health?.model_available
      ? "Available"
      : "Unavailable"
    : "Unknown";
  const calibrationLabel = online
    ? status.health?.ood_calibration_available
      ? "Ready"
      : "Missing"
    : "Unknown";

  return (
    <aside
      aria-label="Main navigation"
      className={`fixed inset-y-0 left-0 z-50 flex w-[264px] max-w-[85vw] flex-col bg-ink text-white transition-transform duration-300 ease-out lg:translate-x-0 ${
        open ? "translate-x-0" : "-translate-x-full"
      }`}
    >
      <div className="flex items-start justify-between border-b border-white/[0.07] px-5 pb-5 pt-6">
        <Link
          href="/"
          onClick={onClose}
          className="flex items-center gap-3 rounded-lg"
        >
          <span className="grid h-10 w-10 shrink-0 place-items-center rounded-xl bg-accent text-white shadow-[0_8px_20px_rgba(198,40,40,0.3)]">
            <Signpost size={21} strokeWidth={2.2} />
          </span>
          <span>
            <span className="block text-[15px] font-bold leading-none tracking-[0.2em]">
              SIGNIFY
            </span>
            <span className="mt-1.5 block text-[9px] font-medium uppercase leading-tight tracking-[0.17em] text-white/40">
              Traffic Sign Intelligence
            </span>
          </span>
        </Link>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close navigation menu"
          className="grid h-8 w-8 place-items-center rounded-lg text-white/50 transition hover:bg-white/[0.08] hover:text-white lg:hidden"
        >
          <X size={18} />
        </button>
      </div>

      <nav className="flex-1 overflow-y-auto px-3 py-5">
        <p className="px-3 text-[10px] font-semibold uppercase tracking-[0.2em] text-white/30">
          Workspace
        </p>
        <ul className="mt-2.5 space-y-1">
          {NAV_ITEMS.map((item) => {
            const active = activePath === item.href;
            const Icon = item.icon;
            return (
              <li key={item.href}>
                <Link
                  href={item.href}
                  onClick={onClose}
                  aria-current={active ? "page" : undefined}
                  className={`group relative flex items-center gap-3 rounded-lg px-3 py-2.5 text-[13px] font-medium transition-colors ${
                    active
                      ? "bg-white/[0.08] text-white"
                      : "text-white/50 hover:bg-white/[0.04] hover:text-white/85"
                  }`}
                >
                  {active && (
                    <span className="absolute inset-y-2 left-0 w-0.5 rounded-full bg-accent" />
                  )}
                  <Icon
                    size={17}
                    strokeWidth={active ? 2.1 : 1.8}
                    className={active ? "text-white" : "text-white/40 group-hover:text-white/70"}
                  />
                  {item.label}
                </Link>
              </li>
            );
          })}
        </ul>

        <div className="mt-7 px-3">
          <p className="text-[10px] font-semibold uppercase tracking-[0.2em] text-white/30">
            Recognized classes
          </p>
          <ul className="mt-3 space-y-2 text-[11px] text-white/45">
            <li className="flex items-center gap-2">
              <span className="h-1.5 w-1.5 rounded-full bg-accent" />
              Speed Limit 30 km/h
            </li>
            <li className="flex items-center gap-2">
              <span className="h-1.5 w-1.5 rounded-full bg-warning" />
              Speed Limit 50 km/h
            </li>
            <li className="flex items-center gap-2">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
              Yield
            </li>
          </ul>
        </div>
      </nav>

      <div className="border-t border-white/[0.07] p-3">
        <div className="rounded-xl border border-white/[0.08] bg-white/[0.04] p-3.5">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[10px] font-semibold uppercase tracking-[0.16em] text-white/40">
              System status
            </span>
            <span className={`h-1.5 w-1.5 rounded-full ${dotClass}`} />
          </div>
          <dl className="mt-3 space-y-2 text-[11px]">
            <div className="flex items-center justify-between gap-2">
              <dt className="text-white/40">Backend</dt>
              <dd
                className={
                  online
                    ? "font-medium text-emerald-300"
                    : checking
                      ? "font-medium text-warning"
                      : "font-medium text-red-300"
                }
              >
                {apiLabel}
              </dd>
            </div>
            <div className="flex items-center justify-between gap-2">
              <dt className="text-white/40">Model</dt>
              <dd
                title={status.health?.model}
                className="font-medium text-white/75"
              >
                {modelLabel}
              </dd>
            </div>
            <div className="flex items-center justify-between gap-2">
              <dt className="text-white/40">OOD calibration</dt>
              <dd className="font-medium text-white/75">{calibrationLabel}</dd>
            </div>
            <div className="flex items-center justify-between gap-2">
              <dt className="text-white/40">App version</dt>
              <dd className="font-medium text-white/75">v1.0.0</dd>
            </div>
          </dl>
        </div>
      </div>
    </aside>
  );
}
