import { useEffect, useState } from "react";
import { AlertCircle, AlertTriangle, CheckCircle2, XCircle } from "lucide-react";
import type { ModelsResponse } from "../api/schemas";
import { ApiClientError, fetchModels } from "../services/api";

export function ModelInformation() {
  const [data, setData] = useState<ModelsResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      setLoading(true);
      setError(null);
      try {
        const res = await fetchModels(controller.signal);
        setData(res);
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") return;
        if (err instanceof ApiClientError) {
          setError(`${err.message}${err.requestId ? ` (request_id: ${err.requestId})` : ""}`);
        } else {
          setError("Failed to fetch model metadata from backend.");
        }
      } finally {
        setLoading(false);
      }
    }
    void load();
    return () => controller.abort();
  }, []);

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-semibold text-zinc-100">Model Information</h2>
        <p className="mt-1 text-sm text-zinc-400">
          Metadata and limitations served directly from{" "}
          <code className="rounded bg-zinc-900 px-1.5 py-0.5 text-xs text-zinc-300">GET /api/v1/models</code>.
        </p>
      </div>

      <div className="rounded-lg border border-amber-800/70 bg-amber-950/30 p-4 text-xs text-amber-200">
        <div className="mb-1 flex items-center gap-2 font-semibold">
          <AlertTriangle className="h-4 w-4 shrink-0" aria-hidden="true" />
          Dataset &amp; Validation Notice
        </div>
        <p>
          Historical replay, not live traffic. These models were trained on historical METR-LA highway sensor readings
          (2012, Los Angeles area — see repository docs; speed unit is unverified in the raw HDF5 file and API). Models
          are not validated for other cities, time periods, or road types. Congestion categories are dataset-relative and
          not an official traffic standard. Evaluation metrics are not exposed by the API and are intentionally omitted.
        </p>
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

      {loading && !data && <p className="text-sm text-zinc-400">Loading model metadata…</p>}

      {data && (
        <>
          <section className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div className="rounded-lg border border-zinc-800 bg-zinc-900/70 p-4 text-sm">
              <h3 className="font-semibold text-zinc-100">Dataset</h3>
              <dl className="mt-3 space-y-2 text-xs text-zinc-300">
                <div className="flex justify-between gap-2">
                  <dt className="text-zinc-500">Name</dt>
                  <dd className="font-mono">{data.dataset}</dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-zinc-500">License status</dt>
                  <dd>{data.dataset_license_status}</dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-zinc-500">Timezone note</dt>
                  <dd className="text-right">{data.input_contract.timezone_note}</dd>
                </div>
              </dl>
            </div>

            <div className="rounded-lg border border-zinc-800 bg-zinc-900/70 p-4 text-sm">
              <h3 className="font-semibold text-zinc-100">Input Contract</h3>
              <dl className="mt-3 space-y-2 text-xs text-zinc-300">
                <div className="flex justify-between gap-2">
                  <dt className="text-zinc-500">Window length</dt>
                  <dd className="font-mono">{data.input_contract.window_length} steps</dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-zinc-500">Sampling interval</dt>
                  <dd className="font-mono">{data.input_contract.sampling_interval_minutes} min</dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-zinc-500">Required features</dt>
                  <dd className="font-mono">{data.input_contract.required_feature_count}</dd>
                </div>
              </dl>
            </div>
          </section>

          <section className="overflow-x-auto rounded-lg border border-zinc-800 bg-zinc-900/70">
            <table className="w-full min-w-[640px] border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-zinc-800 text-zinc-400">
                  <th className="px-4 py-3 font-medium">Model</th>
                  <th className="px-4 py-3 font-medium">Type</th>
                  <th className="px-4 py-3 font-medium">Version</th>
                  <th className="px-4 py-3 font-medium">Horizon</th>
                  <th className="px-4 py-3 font-medium">Status</th>
                  <th className="px-4 py-3 font-medium">Artifact SHA-256</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-800 text-zinc-200">
                {data.models.map((m) => (
                  <tr key={`${m.model_name}-${m.horizon_minutes}`}>
                    <td className="px-4 py-3 font-mono">{m.model_name}</td>
                    <td className="px-4 py-3">{m.model_type}</td>
                    <td className="px-4 py-3 font-mono">{m.model_version}</td>
                    <td className="px-4 py-3 font-mono">
                      +{m.horizon_minutes} min ({m.horizon_steps} steps)
                    </td>
                    <td className="px-4 py-3">
                      <span className="inline-flex items-center gap-1.5">
                        {m.status === "ready" ? (
                          <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
                        ) : (
                          <XCircle className="h-3.5 w-3.5 text-rose-400" aria-hidden="true" />
                        )}
                        {m.status}
                      </span>
                    </td>
                    <td className="px-4 py-3 font-mono text-[11px] text-zinc-400">
                      {m.artifact_sha256 ? `${m.artifact_sha256.slice(0, 16)}…` : "unavailable"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>

          <section className="rounded-lg border border-zinc-800 bg-zinc-900/70 p-4">
            <h3 className="text-sm font-semibold text-zinc-100">Feature Order ({data.input_contract.feature_names.length})</h3>
            <div className="mt-2 flex flex-wrap gap-1.5">
              {data.input_contract.feature_names.map((name) => (
                <span
                  key={name}
                  className="rounded border border-zinc-700 bg-zinc-950 px-2 py-0.5 font-mono text-[11px] text-zinc-300"
                >
                  {name}
                </span>
              ))}
            </div>
          </section>

          <section className="rounded-lg border border-zinc-800 bg-zinc-900/70 p-4">
            <h3 className="text-sm font-semibold text-zinc-100">Limitations (from Phase 5 model cards)</h3>
            <ul className="mt-2 list-disc space-y-1.5 pl-5 text-xs text-zinc-300">
              {data.limitations.map((item, idx) => (
                <li key={idx}>{item}</li>
              ))}
            </ul>
          </section>
        </>
      )}
    </div>
  );
}
