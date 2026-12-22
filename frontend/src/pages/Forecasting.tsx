import { useEffect, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { AlertCircle, AlertTriangle, RefreshCw } from "lucide-react";
import {
  SPEED_UNIT_LABEL,
  type ReplayResponse,
} from "../api/schemas";
import { ApiClientError, fetchReplay, fetchSensors } from "../services/api";
import { CongestionBadge } from "../components/common/CongestionBadge";
import { ForecastChart } from "../components/dashboard/ForecastChart";

const MIN_VAL_INDEX = 12;
const MAX_VAL_INDEX = 5128;

export function Forecasting() {
  const [searchParams] = useSearchParams();
  const initialSensor = searchParams.get("sensor") ?? "";

  const [sensorIds, setSensorIds] = useState<string[]>([]);
  const [sensorId, setSensorId] = useState(initialSensor);
  const [valIndex, setValIndex] = useState("100");
  const [loadingSensors, setLoadingSensors] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [replay, setReplay] = useState<ReplayResponse | null>(null);
  const requestAbortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    async function loadSensors() {
      setLoadingSensors(true);
      try {
        const data = await fetchSensors(controller.signal);
        setSensorIds(data.sensor_ids);
        if (!initialSensor && data.sensor_ids.length > 0) {
          setSensorId(data.sensor_ids[0]);
        } else if (initialSensor && data.sensor_ids.includes(initialSensor)) {
          setSensorId(initialSensor);
        }
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setError(err instanceof Error ? err.message : "Failed to load sensor list.");
      } finally {
        setLoadingSensors(false);
      }
    }
    void loadSensors();
    return () => {
      controller.abort();
      requestAbortRef.current?.abort();
    };
  }, [initialSensor]);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (submitting) return;

    const parsedIdx = Number(valIndex);
    if (!sensorId) {
      setError("Select a sensor identifier.");
      return;
    }
    if (!Number.isInteger(parsedIdx) || parsedIdx < MIN_VAL_INDEX || parsedIdx > MAX_VAL_INDEX) {
      setError(`Validation index must be an integer between ${MIN_VAL_INDEX} and ${MAX_VAL_INDEX}.`);
      return;
    }

    requestAbortRef.current?.abort();
    const controller = new AbortController();
    requestAbortRef.current = controller;

    setSubmitting(true);
    setError(null);
    try {
      const data = await fetchReplay(sensorId, parsedIdx, controller.signal);
      setReplay(data);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") return;
      if (err instanceof ApiClientError) {
        setError(
          `[${err.status} ${err.code}] ${err.message}${
            err.requestId ? ` · request_id: ${err.requestId}` : ""
          }`
        );
      } else {
        setError("Network error while fetching replay forecast.");
      }
    } finally {
      if (requestAbortRef.current === controller) {
        setSubmitting(false);
      }
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-semibold text-zinc-100">Forecasting</h2>
        <p className="mt-1 text-sm text-zinc-400">
          Historical replay, not live traffic. Pick a validation sensor and window index to run all supported horizons via{" "}
          <code className="rounded bg-zinc-900 px-1.5 py-0.5 text-xs text-zinc-300">GET /api/v1/replay</code>.
        </p>
      </div>

      <form
        onSubmit={handleSubmit}
        className="grid grid-cols-1 gap-4 rounded-lg border border-zinc-800 bg-zinc-900/70 p-4 md:grid-cols-4 md:items-end"
      >
        <div className="md:col-span-2">
          <label htmlFor="sensor-select" className="block text-xs font-medium text-zinc-300">
            Sensor ID
          </label>
          <select
            id="sensor-select"
            value={sensorId}
            onChange={(e) => setSensorId(e.target.value)}
            disabled={loadingSensors || sensorIds.length === 0}
            className="mt-1.5 w-full rounded-md border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100 focus:border-sky-500 focus:outline-none"
          >
            {sensorIds.length === 0 && <option value="">No sensors loaded</option>}
            {sensorIds.map((id) => (
              <option key={id} value={id}>
                {id}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label htmlFor="val-index-input" className="block text-xs font-medium text-zinc-300">
            Validation index ({MIN_VAL_INDEX}–{MAX_VAL_INDEX})
          </label>
          <input
            id="val-index-input"
            type="number"
            min={MIN_VAL_INDEX}
            max={MAX_VAL_INDEX}
            step={1}
            value={valIndex}
            onChange={(e) => setValIndex(e.target.value)}
            className="mt-1.5 w-full rounded-md border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100 focus:border-sky-500 focus:outline-none"
          />
        </div>

        <button
          type="submit"
          disabled={submitting || !sensorId}
          className="inline-flex h-[38px] items-center justify-center gap-2 rounded-md border border-sky-600 bg-sky-600 px-4 text-sm font-medium text-white hover:bg-sky-500 disabled:cursor-not-allowed disabled:opacity-50"
        >
          <RefreshCw className={`h-4 w-4 ${submitting ? "animate-spin" : ""}`} aria-hidden="true" />
          {submitting ? "Running…" : "Run Replay Forecast"}
        </button>
      </form>

      {error && (
        <div
          role="alert"
          className="flex items-start gap-2 rounded-lg border border-rose-800 bg-rose-950/50 p-3 text-sm text-rose-200"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      {replay && (
        <div className="space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-zinc-800 bg-zinc-900/50 px-4 py-3 text-xs text-zinc-300">
            <span>
              <strong>{replay.label}</strong> · Split: <span className="font-mono">{replay.split}</span> · Sensor:{" "}
              <span className="font-mono">{replay.sensor_id}</span> · as_of:{" "}
              <span className="font-mono">{replay.as_of}</span>
            </span>
            <span className="font-mono text-zinc-400">request_id: {replay.request_id}</span>
          </div>

          <section className="rounded-lg border border-zinc-800 bg-zinc-900/60 p-5">
            <h3 className="mb-3 text-sm font-semibold text-zinc-100">
              Input Window vs. Multi-Horizon Forecast
            </h3>
            <ForecastChart replay={replay} height={360} />
          </section>

          <section className="grid grid-cols-1 gap-4 lg:grid-cols-3" aria-label="Forecast results by horizon">
            {replay.forecasts.map((fc) => (
              <div
                key={`${fc.sensor_id}-${fc.horizon_minutes}`}
                className="flex flex-col gap-3 rounded-lg border border-zinc-800 bg-zinc-900/70 p-4"
              >
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="text-xs font-medium uppercase tracking-wider text-sky-400">
                      +{fc.horizon_minutes} min horizon
                    </div>
                    <div className="mt-1 text-2xl font-semibold text-zinc-100">
                      {fc.predicted_speed.toFixed(2)}{" "}
                      <span className="text-xs font-normal text-zinc-400">{SPEED_UNIT_LABEL}</span>
                    </div>
                  </div>
                  <CongestionBadge congestion={fc.congestion} />
                </div>

                {fc.actual_observed_speed !== null && fc.actual_observed_speed !== undefined && (
                  <div className="rounded-md border border-emerald-900/70 bg-emerald-950/30 px-2.5 py-1.5 text-xs text-emerald-300">
                    Observed (historical): {fc.actual_observed_speed.toFixed(2)} {SPEED_UNIT_LABEL}
                  </div>
                )}

                <dl className="space-y-1.5 text-xs text-zinc-300">
                  <div className="flex justify-between gap-2">
                    <dt className="text-zinc-500">Forecast time</dt>
                    <dd className="font-mono text-right">{fc.forecast_timestamp}</dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-zinc-500">Model</dt>
                    <dd className="font-mono text-right">
                      {fc.model_name} ({fc.model_version})
                    </dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-zinc-500">Imputed fraction</dt>
                    <dd className="font-mono">{(fc.imputed_fraction * 100).toFixed(1)}%</dd>
                  </div>
                  {fc.prediction_interval && (
                    <div className="flex justify-between gap-2">
                      <dt className="text-zinc-500">{fc.prediction_interval.nominal_level} interval</dt>
                      <dd className="font-mono text-right">
                        [{fc.prediction_interval.lower.toFixed(2)}, {fc.prediction_interval.upper.toFixed(2)}] (cov{" "}
                        {(fc.prediction_interval.measured_validation_coverage * 100).toFixed(1)}%)
                      </dd>
                    </div>
                  )}
                </dl>

                <div className="border-t border-zinc-800 pt-2 text-[11px] text-zinc-400">
                  <div>{fc.congestion.basis} ({fc.congestion.threshold_version})</div>
                  <div className="mt-0.5">{fc.timezone_note}</div>
                </div>

                {fc.warnings.length > 0 && (
                  <div className="rounded-md border border-amber-700/70 bg-amber-950/40 p-2 text-xs text-amber-200">
                    <div className="mb-1 flex items-center gap-1.5 font-medium">
                      <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
                      Warnings
                    </div>
                    <ul className="list-disc space-y-0.5 pl-4">
                      {fc.warnings.map((w, i) => (
                        <li key={i}>{w}</li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            ))}
          </section>
        </div>
      )}
    </div>
  );
}
