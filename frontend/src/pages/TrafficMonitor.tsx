import { useEffect, useState } from "react";
import { AlertCircle, Clock, Radio, ShieldCheck } from "lucide-react";
import {
  fetchTrafficCongestion,
  fetchTrafficLatest,
  fetchTrafficStatus,
  fetchTrafficVerification,
  ApiClientError,
} from "../services/api";
import type {
  TrafficCongestionResponse,
  TrafficObservation,
  TrafficStatus,
  TrafficVerificationResponse,
} from "../api/trafficSchemas";
import { CongestionBadge } from "../components/common/CongestionBadge";
import { TrafficMap } from "../components/map/TrafficMap";

export function TrafficMonitor() {
  const [status, setStatus] = useState<TrafficStatus | null>(null);
  const [observations, setObservations] = useState<TrafficObservation[]>([]);
  const [congestion, setCongestion] = useState<TrafficCongestionResponse | null>(null);
  const [verification, setVerification] = useState<TrafficVerificationResponse | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      setLoading(true);
      setError(null);
      try {
        const [st, lat, cg, ver] = await Promise.all([
          fetchTrafficStatus(controller.signal),
          fetchTrafficLatest(controller.signal),
          fetchTrafficCongestion(controller.signal),
          fetchTrafficVerification(controller.signal),
        ]);
        setStatus(st);
        setObservations(lat.observations);
        setCongestion(cg);
        setVerification(ver);
        if (lat.observations.length > 0) {
          setSelectedId((prev) => prev ?? lat.observations[0].segment_id);
        }
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") return;
        if (err instanceof ApiClientError) {
          setError(`${err.message}${err.requestId ? ` (request_id: ${err.requestId})` : ""}`);
        } else {
          setError("Unable to load Phase 8 traffic monitor data.");
        }
      } finally {
        setLoading(false);
      }
    }
    void load();
    const timer = window.setInterval(() => {
      if (!document.hidden) void load();
    }, 30_000);
    return () => {
      controller.abort();
      window.clearInterval(timer);
    };
  }, []);

  const selected = observations.find((o) => o.segment_id === selectedId) ?? null;

  return (
    <div className="space-y-6">
      <div className="rounded-lg border border-sky-800/70 bg-sky-950/30 px-4 py-3 text-xs text-sky-200">
        <strong>Mode:</strong> {status?.mode_label ?? "historical replay, not live traffic"} ·{" "}
        <strong>Source:</strong> {status?.source ?? "—"} ·{" "}
        <strong>Timezone:</strong> {status?.source_timezone ?? "America/Los_Angeles"} ·{" "}
        <strong>Forecasts:</strong> {status?.forecasts_enabled ? "enabled" : "disabled"} ({status?.compatibility_status ?? "loading"})
      </div>

      {error && (
        <div role="alert" className="flex items-start gap-2 rounded-lg border border-rose-800 bg-rose-950/50 p-3 text-sm text-rose-200">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-lg border border-zinc-800 bg-zinc-900/70 p-4">
          <div className="flex items-center justify-between text-xs uppercase text-zinc-400">
            <span>Freshness (virtual clock)</span>
            <Clock className="h-4 w-4 text-zinc-500" aria-hidden="true" />
          </div>
          <div className="mt-2 text-2xl font-semibold capitalize text-zinc-100">
            {status?.freshness_status ?? "—"}
          </div>
          <p className="mt-1 text-xs text-zinc-400">
            Age: {status?.freshness_age_minutes !== null && status?.freshness_age_minutes !== undefined ? `${status.freshness_age_minutes} min` : "—"}
          </p>
        </div>

        <div className="rounded-lg border border-zinc-800 bg-zinc-900/70 p-4">
          <div className="flex items-center justify-between text-xs uppercase text-zinc-400">
            <span>Replay Cursor</span>
            <Radio className="h-4 w-4 text-zinc-500" aria-hidden="true" />
          </div>
          <div className="mt-2 text-2xl font-semibold text-zinc-100">
            {status ? `Step ${status.cursor_index}` : "—"}
          </div>
          <p className="mt-1 truncate font-mono text-[11px] text-zinc-400">
            {status?.latest_observation_utc ?? "No observations ingested"}
          </p>
        </div>

        <div className="rounded-lg border border-zinc-800 bg-zinc-900/70 p-4">
          <div className="flex items-center justify-between text-xs uppercase text-zinc-400">
            <span>Compatibility Gate</span>
            <ShieldCheck className="h-4 w-4 text-zinc-500" aria-hidden="true" />
          </div>
          <div className="mt-2 text-2xl font-semibold capitalize text-zinc-100">
            {status?.compatibility_status ?? "—"}
          </div>
          <p className="mt-1 text-xs text-zinc-400">{status?.sensor_count ?? 0} verified sensors</p>
        </div>

        <div className="rounded-lg border border-zinc-800 bg-zinc-900/70 p-4">
          <div className="text-xs uppercase text-zinc-400">Verified Forecast Pairs</div>
          <div className="mt-2 text-2xl font-semibold text-zinc-100">
            {verification ? verification.total_verified_pairs.toLocaleString() : "—"}
          </div>
          <p className="mt-1 text-xs text-zinc-400">Observed targets only</p>
        </div>
      </section>

      {congestion && (
        <section className="rounded-lg border border-zinc-800 bg-zinc-900/60 p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-zinc-100">
              Full-Network Congestion Distribution ({congestion.total_sensors} sensors)
            </h3>
            <span className="text-[11px] text-zinc-400">
              {congestion.basis} ({congestion.threshold_version})
            </span>
          </div>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
            {(["low", "moderate", "high", "severe", "unavailable"] as const).map((cat) => (
              <div key={cat} className="rounded-md border border-zinc-800 bg-zinc-950/70 p-3 text-center">
                <div className="text-xs uppercase text-zinc-400">{cat}</div>
                <div className="mt-1 text-xl font-semibold text-zinc-100">{congestion.counts[cat]}</div>
              </div>
            ))}
          </div>
        </section>
      )}

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        <section className="rounded-lg border border-zinc-800 bg-zinc-900/60 p-4 lg:col-span-2">
          <h3 className="mb-3 text-sm font-semibold text-zinc-100">METR-LA Sensor Map</h3>
          {loading && observations.length === 0 ? (
            <p className="text-sm text-zinc-400">Loading sensor observations…</p>
          ) : (
            <TrafficMap
              observations={observations}
              selectedSensorId={selectedId}
              onSelect={setSelectedId}
            />
          )}
        </section>

        <section className="space-y-4 rounded-lg border border-zinc-800 bg-zinc-900/60 p-4">
          <h3 className="text-sm font-semibold text-zinc-100">Selected Sensor Detail</h3>
          {selected ? (
            <div className="space-y-3 text-xs text-zinc-300">
              <div className="flex items-center justify-between">
                <span className="font-mono text-base font-semibold text-zinc-100">{selected.segment_id}</span>
                <CongestionBadge congestion={selected.congestion} />
              </div>
              <dl className="space-y-1.5">
                <div className="flex justify-between gap-2">
                  <dt className="text-zinc-500">Latest speed</dt>
                  <dd className="font-mono">
                    {selected.speed !== null ? `${selected.speed.toFixed(2)} ${status?.unit ?? ""}` : "missing (null)"}
                  </dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-zinc-500">Local time ({selected.source_timezone})</dt>
                  <dd className="font-mono">{selected.local_timestamp}</dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-zinc-500">UTC time</dt>
                  <dd className="font-mono">{selected.timestamp_utc}</dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-zinc-500">Quality</dt>
                  <dd>{selected.quality_status}</dd>
                </div>
              </dl>
              <p className="border-t border-zinc-800 pt-2 text-[11px] text-zinc-400">
                {selected.congestion.basis} ({selected.congestion.threshold_version})
              </p>
            </div>
          ) : (
            <p className="text-xs text-zinc-400">Select a sensor on the map or table below.</p>
          )}

          {verification && verification.by_horizon.length > 0 && (
            <div className="border-t border-zinc-800 pt-4">
              <h4 className="mb-2 text-xs font-semibold uppercase text-zinc-300">
                Running Forecast Verification
              </h4>
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="text-zinc-500">
                    <th className="py-1">Horizon</th>
                    <th className="py-1">n</th>
                    <th className="py-1">MAE</th>
                    <th className="py-1">RMSE</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-800 font-mono text-zinc-200">
                  {verification.by_horizon.map((h) => (
                    <tr key={h.horizon_minutes}>
                      <td className="py-1">+{h.horizon_minutes}m</td>
                      <td className="py-1">{h.n_verified}</td>
                      <td className="py-1">{h.mae.toFixed(2)}</td>
                      <td className="py-1">{h.rmse.toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </div>

      <section className="overflow-x-auto rounded-lg border border-zinc-800 bg-zinc-900/60 p-4">
        <h3 className="mb-3 text-sm font-semibold text-zinc-100">
          Keyboard-Accessible Sensor Table (Map Alternative)
        </h3>
        <div className="max-h-72 overflow-y-auto">
          <table className="w-full min-w-[560px] border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-zinc-800 text-zinc-400">
                <th className="px-2 py-2">Sensor ID</th>
                <th className="px-2 py-2">Speed</th>
                <th className="px-2 py-2">Congestion</th>
                <th className="px-2 py-2">Quality</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-800 text-zinc-200">
              {observations.map((o) => (
                <tr key={o.segment_id} className={o.segment_id === selectedId ? "bg-sky-950/40" : ""}>
                  <td className="px-2 py-1.5">
                    <button
                      type="button"
                      onClick={() => setSelectedId(o.segment_id)}
                      className="font-mono text-sky-400 underline-offset-2 hover:underline focus:outline-none focus:ring-1 focus:ring-sky-500"
                    >
                      {o.segment_id}
                    </button>
                  </td>
                  <td className="px-2 py-1.5 font-mono">
                    {o.speed !== null ? o.speed.toFixed(2) : "null"}
                  </td>
                  <td className="px-2 py-1.5">
                    <CongestionBadge congestion={o.congestion} />
                  </td>
                  <td className="px-2 py-1.5">{o.quality_status}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
