import { useEffect, useState } from "react";
import { AlertCircle, AlertTriangle, BarChart3 } from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  ApiClientError,
  fetchTrafficAnomalies,
  fetchTrafficPatterns,
} from "../services/api";
import type { TrafficAnomaly, TrafficPatternsResponse } from "../api/trafficSchemas";

export function TrafficIntelligence() {
  const [anomalies, setAnomalies] = useState<TrafficAnomaly[]>([]);
  const [patterns, setPatterns] = useState<TrafficPatternsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      setLoading(true);
      setError(null);
      try {
        const [anom, pat] = await Promise.all([
          fetchTrafficAnomalies(controller.signal),
          fetchTrafficPatterns(controller.signal),
        ]);
        setAnomalies(anom.anomalies);
        setPatterns(pat);
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") return;
        if (err instanceof ApiClientError) {
          setError(`${err.message}${err.requestId ? ` (request_id: ${err.requestId})` : ""}`);
        } else {
          setError("Unable to load traffic intelligence data.");
        }
      } finally {
        setLoading(false);
      }
    }
    void load();
    return () => controller.abort();
  }, []);

  const trafficDrops = anomalies.filter((a) => a.anomaly_type === "traffic_speed_drop");
  const qualityAlerts = anomalies.filter((a) => a.anomaly_type === "sensor_quality");

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-semibold text-zinc-100">Traffic Intelligence</h2>
        <p className="mt-1 text-sm text-zinc-400">
          Interpretable median/MAD anomalies (training-split baselines) and template-based hourly patterns.
          No ground-truth incident labels exist; precision/recall are intentionally omitted.
        </p>
      </div>

      {error && (
        <div role="alert" className="flex items-start gap-2 rounded-lg border border-rose-800 bg-rose-950/50 p-3 text-sm text-rose-200">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      {loading && !patterns && <p className="text-sm text-zinc-400">Loading analytics…</p>}

      {patterns && (
        <section className="space-y-4 rounded-lg border border-zinc-800 bg-zinc-900/60 p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
              <BarChart3 className="h-4 w-4 text-sky-400" aria-hidden="true" />
              Weekday vs. Weekend Hourly Profile ({patterns.year}, {patterns.source_timezone})
            </h3>
            <span className="text-[11px] text-zinc-400">
              {patterns.n_observed_readings.toLocaleString()} observed · {patterns.n_missing_excluded.toLocaleString()} missing excluded
            </span>
          </div>

          <div style={{ width: "100%", height: 280 }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={patterns.hourly_profile} margin={{ top: 10, right: 20, left: 10, bottom: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#27272a" />
                <XAxis dataKey="label" stroke="#a1a1aa" tick={{ fill: "#a1a1aa", fontSize: 11 }} />
                <YAxis stroke="#a1a1aa" tick={{ fill: "#a1a1aa", fontSize: 11 }} domain={["auto", "auto"]} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#18181b",
                    borderColor: "#3f3f46",
                    borderRadius: "8px",
                    fontSize: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <Line type="monotone" dataKey="weekday_mean" name="Weekday mean" stroke="#38bdf8" strokeWidth={2} connectNulls={false} isAnimationActive={false} />
                <Line type="monotone" dataKey="weekend_mean" name="Weekend mean" stroke="#34d399" strokeWidth={2} connectNulls={false} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>

          <div className="space-y-1.5 border-t border-zinc-800 pt-3 text-xs text-zinc-300">
            <h4 className="font-semibold text-zinc-200">Computed Template Insights</h4>
            <ul className="list-disc space-y-1 pl-5">
              {patterns.insights.map((ins, i) => (
                <li key={i}>{ins}</li>
              ))}
            </ul>
          </div>
        </section>
      )}

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <section className="rounded-lg border border-zinc-800 bg-zinc-900/60 p-4">
          <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold text-zinc-100">
            <AlertTriangle className="h-4 w-4 text-amber-400" aria-hidden="true" />
            Traffic Speed Drops ({trafficDrops.length})
          </h3>
          {trafficDrops.length === 0 ? (
            <p className="text-xs text-zinc-400">No traffic speed-drop anomalies detected in current window.</p>
          ) : (
            <div className="max-h-80 space-y-2 overflow-y-auto">
              {trafficDrops.slice(0, 30).map((a) => (
                <div key={a.id} className="rounded-md border border-zinc-800 bg-zinc-950/70 p-3 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono font-semibold text-zinc-100">Sensor {a.sensor_id}</span>
                    <span className="rounded border border-amber-700/70 bg-amber-950/50 px-1.5 py-0.5 text-[10px] uppercase text-amber-300">
                      {a.severity}
                    </span>
                  </div>
                  <p className="mt-1 text-zinc-300">{a.message}</p>
                  <p className="mt-1 font-mono text-[11px] text-zinc-400">
                    obs={a.observed_speed ?? "—"} · baseline={a.baseline_speed ?? "—"} · z={a.score ?? "—"} · {a.start_utc}
                  </p>
                </div>
              ))}
            </div>
          )}
        </section>

        <section className="rounded-lg border border-zinc-800 bg-zinc-900/60 p-4">
          <h3 className="mb-3 text-sm font-semibold text-zinc-100">
            Sensor Quality Anomalies ({qualityAlerts.length})
          </h3>
          {qualityAlerts.length === 0 ? (
            <p className="text-xs text-zinc-400">No flat-line or implausible sensor-quality anomalies detected.</p>
          ) : (
            <div className="max-h-80 space-y-2 overflow-y-auto">
              {qualityAlerts.slice(0, 30).map((a) => (
                <div key={a.id} className="rounded-md border border-zinc-800 bg-zinc-950/70 p-3 text-xs">
                  <div className="font-mono font-semibold text-zinc-100">Sensor {a.sensor_id}</div>
                  <p className="mt-1 text-zinc-300">{a.message}</p>
                  <p className="mt-1 font-mono text-[11px] text-zinc-400">{a.start_utc}</p>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
