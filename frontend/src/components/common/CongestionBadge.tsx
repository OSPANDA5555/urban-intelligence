import { AlertOctagon, AlertTriangle, CheckCircle2, Info, MinusCircle } from "lucide-react";
import type { CongestionInfo } from "../../api/schemas";

interface Props {
  congestion: CongestionInfo;
  showBasis?: boolean;
}

const STYLE_MAP: Record<string, { label: string; cls: string; Icon: typeof CheckCircle2 }> = {
  low: {
    label: "Low",
    cls: "border-emerald-700/70 bg-emerald-950/60 text-emerald-300",
    Icon: CheckCircle2,
  },
  moderate: {
    label: "Moderate",
    cls: "border-sky-700/70 bg-sky-950/60 text-sky-300",
    Icon: Info,
  },
  high: {
    label: "High",
    cls: "border-amber-600/70 bg-amber-950/60 text-amber-300",
    Icon: AlertTriangle,
  },
  severe: {
    label: "Severe",
    cls: "border-rose-600/70 bg-rose-950/60 text-rose-300",
    Icon: AlertOctagon,
  },
};

export function CongestionBadge({ congestion, showBasis = false }: Props) {
  const cat = congestion.category;
  if (!cat || !(cat in STYLE_MAP)) {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-md border border-zinc-700 bg-zinc-900 px-2 py-0.5 text-xs text-zinc-300">
        <MinusCircle className="h-3.5 w-3.5" aria-hidden="true" />
        Unavailable
      </span>
    );
  }
  const { label, cls, Icon } = STYLE_MAP[cat];
  return (
    <div className="inline-flex flex-col gap-1">
      <span className={`inline-flex w-fit items-center gap-1.5 rounded-md border px-2 py-0.5 text-xs font-medium ${cls}`}>
        <Icon className="h-3.5 w-3.5" aria-hidden="true" />
        {label} congestion
      </span>
      {showBasis && (
        <span className="text-[11px] text-zinc-400">
          {congestion.basis} ({congestion.threshold_version})
        </span>
      )}
    </div>
  );
}
