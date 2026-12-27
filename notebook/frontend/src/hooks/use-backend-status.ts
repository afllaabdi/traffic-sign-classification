"use client";

import { useEffect, useState } from "react";
import { fetchHealth, type HealthResponse } from "@/lib/api";

export type BackendStatus = {
  state: "checking" | "online" | "offline";
  health: HealthResponse | null;
};

export function useBackendStatus(intervalMs = 15000): BackendStatus {
  const [status, setStatus] = useState<BackendStatus>({
    state: "checking",
    health: null,
  });

  useEffect(() => {
    let active = true;
    let controller: AbortController | null = null;

    async function check() {
      controller?.abort();
      controller = new AbortController();
      const timeoutId = window.setTimeout(() => controller?.abort(), 4000);

      try {
        const health = await fetchHealth(controller.signal);
        if (active) {
          setStatus({ state: "online", health });
        }
      } catch {
        if (active) {
          setStatus({ state: "offline", health: null });
        }
      } finally {
        window.clearTimeout(timeoutId);
      }
    }

    check();
    const intervalId = window.setInterval(check, intervalMs);

    return () => {
      active = false;
      controller?.abort();
      window.clearInterval(intervalId);
    };
  }, [intervalMs]);

  return status;
}
