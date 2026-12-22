import { useEffect, useState } from "react";
import { AlertCircle, CheckCircle2, Clock, Loader2 } from "lucide-react";
import type { ConnectionState } from "../../hooks/useBackendStatus";

interface Props {
  connection: ConnectionState;
}

export function Header({ connection }: Props) {
  const [clock, setClock] = useState(() => new Date().toLocaleTimeString());

  useEffect(() => {
    const id = window.setInterval(() => setClock(new Date().toLocaleTimeString()), 1000);
    return () => window.clearInterval(id);
  }, []);

  const statusMeta = {
    checking: { text: "Checking API…", cls: "border-zinc-700 text-zinc-300", Icon: Loader2 },
    ready: { text: "API Ready", cls: "border-emerald-700/70 bg-emerald-950/50 text-emerald-300", Icon: CheckCircle2 },
    not_ready: { text: "Models Not Ready (503)", cls: "border-amber-600/70 bg-amber-950/50 text-amber-300", Icon: AlertCircle },
    unreachable: { text: "Backend Unreachable", cls: "border-rose-700/70 bg-rose-950/50 text-rose-300", Icon: AlertCircle },
  }[connection];

  const { Icon } = statusMeta;

  return (
    <header className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800 bg-zinc-950/90 px-5 py-3">
      <div className="flex items-center gap-2">
        <span className="rounded border border-amber-700/60 bg-amber-950/40 px-2 py-0.5 text-[11px] font-medium text-amber-300">
          Historical replay, not live traffic
        </span>
      </div>

      <div className="flex items-center gap-3">
        <div
          role="status"
          aria-live="polite"
          className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium ${statusMeta.cls}`}
        >
          <Icon className={`h-3.5 w-3.5 ${connection === "checking" ? "animate-spin" : ""}`} aria-hidden="true" />
          {statusMeta.text}
        </div>
        <div className="hidden items-center gap-1.5 text-xs text-zinc-400 sm:flex" title="Your local browser clock (not dataset time)">
          <Clock className="h-3.5 w-3.5" aria-hidden="true" />
          <span>Local: {clock}</span>
        </div>
      </div>
    </header>
  );
}
