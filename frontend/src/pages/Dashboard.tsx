import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Activity, AlertCircle, Cpu, Database, Radio, ArrowRight } from "lucide-react";
import type { BackendStatus } from "../hooks/useBackendStatus";
import { fetchReplay, fetchSensors, ApiClientError } from "../services/api";
import type { ReplayResponse } from "../api/schemas";
import { MetricCard } from "../components/dashboard/MetricCard";
import { ForecastChart } from "../components/dashboard/ForecastChart";

interface Props {
  status: BackendStatus;
}

const DEFAULT_SAMPLE_INDEX = 100;

export function Dashboard({ status }: Props) {
  const [sensorCount, setSensorCount] = useState<number | null>(null);
  const [firstSensor, setFirstSensor] = useState<string | null>(null);
  const [sampleReplay, setSampleReplay] = useState<ReplayResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      setLoading(true);
      setError(null);
      try {
        const sensors = await fetchSensors(controller.signal);
        setSensorCount(sensors.count);
        const target = sensors.sensor_ids[0];
        if (target) {
          setFirstSensor(target);
          const replay = await fetchReplay(target, DEFAULT_SAMPLE_INDEX, controller.signal);
          setSampleReplay(replay);
        }
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") return;
        if (err instanceof ApiClientError) {
          setError(`${err.message}${err.requestId ? ` (request_id: ${err.requestId})` : ""}`);
        } else {
          setError("Unable to reach backend API.");
        }
      } finally {
        setLoading(false);
      }
    }
    void load();
    return () => controller.abort();
  }, []);

  const readyModels = status.health
    ? Object.values(status.health.models).filter((m) => m.status === "ready").length
    : null;
  const totalModels = status.health ? Object.keys(status.health.models).length : null;
  const horizons = status.health?.available_horizons ?? [];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h2 className="text-xl font-semibold text-zinc-100">Overview</h2>
          <p className="mt-1 text-sm text-zinc-400">
            Historical replay, not live traffic. Served from Phase 5 selected METR-LA models.
          </p>
        </div>
        <Link
          to="/forecasting"
          className="inline-flex items-center gap-2 rounded-md border border-sky-700 bg-sky-950/70 px-3 py-2 text-xs font-medium text-sky-200 hover:bg-sky-900/70"
        >
          Open Forecasting
          <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
        </Link>
      </div>

      {error && (
        <div
          role="alert"
          className="flex items-start gap-2 rounded-lg border border-rose-800 bg-rose-950/50 p-3 text-sm text-rose-200"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4" aria-label="System metrics">
        <MetricCard
          label="Available Sensors"
          value={sensorCount !== null ? String(sensorCount) : "—"}
          hint="IDs only; no coordinates served"
          icon={<Radio className="h-4 w-4" aria-hidden="true" />}
        />
        <MetricCard
          label="Loaded Models"
          value={readyModels !== null && totalModels !== null ? `${readyModels} / ${totalModels}` : "—"}
          hint={status.connection === "ready" ? "SHA-256 verified" : `Status: ${status.connection}`}
          icon={<Cpu className="h-4 w-4" aria-hidden="true" />}
        />
        <MetricCard
          label="Supported Horizons"
          value={horizons.length > 0 ? horizons.map((h) => `${h}m`).join(", ") : "—"}
          hint="Direct forecast per horizon"
          icon={<Activity className="h-4 w-4" aria-hidden="true" />}
        />
        <MetricCard
          label="Network Congestion"
          value="Unavailable"
          hint="Batch limit (64) < 207 sensors"
          icon={<Database className="h-4 w-4" aria-hidden="true" />}
          muted
        />
      </section>

      <section className="rounded-lg border border-zinc-800 bg-zinc-900/60 p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-zinc-100">
              Sample Forecast Overview {firstSensor ? `— Sensor ${firstSensor}` : ""}
            </h3>
            <p className="text-xs text-zinc-400">
              {sampleReplay
                ? `Validation replay index ${DEFAULT_SAMPLE_INDEX} · as_of ${sampleReplay.as_of}`
                : "Fetched from GET /api/v1/replay (historical replay, not live traffic)"}
            </p>
          </div>
          {sampleReplay && (
            <span className="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 font-mono text-[11px] text-zinc-400">
              request_id: {sampleReplay.request_id}
            </span>
          )}
        </div>

        {loading && !sampleReplay && (
          <div className="flex h-64 items-center justify-center text-sm text-zinc-400">
            Loading validation replay…
          </div>
        )}
        {!loading && !sampleReplay && (
          <div className="flex h-64 items-center justify-center rounded-lg border border-dashed border-zinc-800 text-sm text-zinc-500">
            Sample replay unavailable while backend is unreachable or not ready.
          </div>
        )}
        {sampleReplay && <ForecastChart replay={sampleReplay} />}
      </section>
    </div>
  );
}
