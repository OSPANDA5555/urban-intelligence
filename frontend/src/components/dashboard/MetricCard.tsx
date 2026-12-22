import type { ReactNode } from "react";

interface Props {
  label: string;
  value: string;
  hint?: string;
  icon?: ReactNode;
  muted?: boolean;
}

export function MetricCard({ label, value, hint, icon, muted = false }: Props) {
  return (
    <div className="rounded-lg border border-zinc-800 bg-zinc-900/70 p-4">
      <div className="flex items-center justify-between gap-2 text-xs font-medium uppercase tracking-wider text-zinc-400">
        <span>{label}</span>
        {icon && <span className="text-zinc-500">{icon}</span>}
      </div>
      <div className={`mt-2 text-2xl font-semibold tracking-tight ${muted ? "text-zinc-500" : "text-zinc-100"}`}>
        {value}
      </div>
      {hint && <p className="mt-1 text-xs text-zinc-400">{hint}</p>}
    </div>
  );
}
