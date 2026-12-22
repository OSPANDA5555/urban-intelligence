import { useEffect, useState } from "react";
import { fetchHealth, fetchReady } from "../services/api";
import type { HealthResponse } from "../api/schemas";

export type ConnectionState = "checking" | "ready" | "not_ready" | "unreachable";

export interface BackendStatus {
  connection: ConnectionState;
  health: HealthResponse | null;
}

export function useBackendStatus(pollIntervalMs = 20_000): BackendStatus {
  const [status, setStatus] = useState<BackendStatus>({
    connection: "checking",
    health: null,
  });

  useEffect(() => {
    let active = true;
    let controller: AbortController | null = null;

    async function check() {
      if (document.hidden) return;
      controller?.abort();
      controller = new AbortController();
      try {
        const health = await fetchHealth(controller.signal);
        const ready = await fetchReady(controller.signal);
        if (!active) return;
        setStatus({
          connection: ready.ready ? "ready" : "not_ready",
          health,
        });
      } catch (err) {
        if (!active) return;
        if (err instanceof DOMException && err.name === "AbortError") return;
        setStatus({ connection: "unreachable", health: null });
      }
    }

    void check();
    const timer = window.setInterval(() => void check(), pollIntervalMs);
    const onVisibility = () => {
      if (!document.hidden) void check();
    };
    document.addEventListener("visibilitychange", onVisibility);

    return () => {
      active = false;
      controller?.abort();
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [pollIntervalMs]);

  return status;
}
