import {
  Area,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { SPEED_UNIT_LABEL, type ReplayResponse } from "../../api/schemas";

interface Props {
  replay: ReplayResponse;
  height?: number;
}

interface ChartPoint {
  timestamp: string;
  shortLabel: string;
  observedWindow: number | null;
  predicted: number | null;
  actualTarget: number | null;
  intervalBand: [number, number] | null;
  modelLabel?: string;
  horizonMinutes?: number;
}

function shortenTimestamp(ts: string): string {
  // Keep raw timestamp substring without Date() conversion so timezone is never shifted.
  return ts.length >= 16 ? ts.slice(11, 16) : ts;
}

export function ForecastChart({ replay, height = 320 }: Props) {
  const points: ChartPoint[] = [];

  if (replay.input_window) {
    replay.input_window.timestamps.forEach((ts, idx) => {
      const val = replay.input_window!.speeds[idx] ?? null;
      points.push({
        timestamp: ts,
        shortLabel: shortenTimestamp(ts),
        observedWindow: val,
        predicted: null,
        actualTarget: null,
        intervalBand: null,
      });
    });
  }

  replay.forecasts.forEach((fc) => {
    const band: [number, number] | null = fc.prediction_interval
      ? [fc.prediction_interval.lower, fc.prediction_interval.upper]
      : null;
    points.push({
      timestamp: fc.forecast_timestamp,
      shortLabel: `+${fc.horizon_minutes}m`,
      observedWindow: null,
      predicted: fc.predicted_speed,
      actualTarget: fc.actual_observed_speed ?? null,
      intervalBand: band,
      modelLabel: `${fc.model_name} (${fc.model_version})`,
      horizonMinutes: fc.horizon_minutes,
    });
  });

  if (points.length === 0) {
    return (
      <div className="flex h-64 items-center justify-center rounded-lg border border-zinc-800 bg-zinc-900/40 text-sm text-zinc-400">
        No input window or forecast points available to plot.
      </div>
    );
  }

  const firstInterval = replay.forecasts.find((f) => f.prediction_interval)?.prediction_interval;
  const bandName = firstInterval
    ? `${firstInterval.nominal_level} interval (val coverage ${(firstInterval.measured_validation_coverage * 100).toFixed(1)}%)`
    : "Prediction interval";

  return (
    <div className="w-full">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs text-zinc-400">
        <span>Historical replay, not live traffic · timestamps as provided, timezone not verified</span>
        <span>Y-axis: {SPEED_UNIT_LABEL}</span>
      </div>
      <div style={{ width: "100%", height }}>
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={points} margin={{ top: 10, right: 20, left: 10, bottom: 20 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#27272a" />
            <XAxis
              dataKey="timestamp"
              tickFormatter={(v: string) => shortenTimestamp(v)}
              stroke="#a1a1aa"
              tick={{ fill: "#a1a1aa", fontSize: 11 }}
              minTickGap={24}
            />
            <YAxis
              stroke="#a1a1aa"
              tick={{ fill: "#a1a1aa", fontSize: 11 }}
              domain={["auto", "auto"]}
              label={{
                value: SPEED_UNIT_LABEL,
                angle: -90,
                position: "insideLeft",
                fill: "#a1a1aa",
                fontSize: 11,
                offset: 0,
              }}
            />
            <Tooltip
              contentStyle={{
                backgroundColor: "#18181b",
                borderColor: "#3f3f46",
                borderRadius: "8px",
                color: "#f4f4f5",
                fontSize: "12px",
              }}
              labelFormatter={(label) => `Timestamp: ${String(label)} (raw, timezone unverified)`}
              formatter={(value, name) => {
                if (Array.isArray(value)) {
                  return [
                    `${Number(value[0]).toFixed(2)} – ${Number(value[1]).toFixed(2)} ${SPEED_UNIT_LABEL}`,
                    name,
                  ];
                }
                if (typeof value === "number") {
                  return [`${value.toFixed(2)} ${SPEED_UNIT_LABEL}`, name];
                }
                return ["null (missing)", name];
              }}
            />
            <Legend wrapperStyle={{ fontSize: "12px", color: "#d4d4d8" }} />
            <ReferenceLine
              x={replay.as_of}
              stroke="#71717a"
              strokeDasharray="4 4"
              label={{ value: "as_of", fill: "#a1a1aa", fontSize: 10, position: "top" }}
            />
            {firstInterval && (
              <Area
                type="monotone"
                dataKey="intervalBand"
                name={bandName}
                fill="#0ea5e9"
                fillOpacity={0.18}
                stroke="none"
                connectNulls={false}
                isAnimationActive={false}
              />
            )}
            <Line
              type="monotone"
              dataKey="observedWindow"
              name="Observed input window"
              stroke="#e4e4e7"
              strokeWidth={2}
              dot={{ r: 3, fill: "#e4e4e7" }}
              connectNulls={false}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="predicted"
              name="Predicted speed"
              stroke="#38bdf8"
              strokeWidth={2.5}
              strokeDasharray="5 4"
              dot={{ r: 4, fill: "#38bdf8" }}
              connectNulls={false}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="actualTarget"
              name="Observed (historical)"
              stroke="#34d399"
              strokeWidth={2}
              dot={{ r: 4, fill: "#34d399" }}
              connectNulls={false}
              isAnimationActive={false}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
