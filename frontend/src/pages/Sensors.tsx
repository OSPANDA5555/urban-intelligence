import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { AlertCircle, ArrowRight, Search } from "lucide-react";
import { ApiClientError, fetchSensors } from "../services/api";

export function Sensors() {
  const [sensorIds, setSensorIds] = useState<string[]>([]);
  const [query, setQuery] = useState("");
  const [debouncedQuery, setDebouncedQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const timer = window.setTimeout(() => setDebouncedQuery(query.trim()), 150);
    return () => window.clearTimeout(timer);
  }, [query]);

  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      setLoading(true);
      setError(null);
      try {
        const res = await fetchSensors(controller.signal);
        setSensorIds(res.sensor_ids);
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") return;
        if (err instanceof ApiClientError) {
          setError(`${err.message}${err.requestId ? ` (request_id: ${err.requestId})` : ""}`);
        } else {
          setError("Failed to fetch sensors from backend.");
        }
      } finally {
        setLoading(false);
      }
    }
    void load();
    return () => controller.abort();
  }, []);

  const filtered = useMemo(() => {
    if (!debouncedQuery) return sensorIds;
    const q = debouncedQuery.toLowerCase();
    return sensorIds.filter((id) => id.toLowerCase().includes(q));
  }, [sensorIds, debouncedQuery]);

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-semibold text-zinc-100">Sensor Explorer</h2>
        <p className="mt-1 text-sm text-zinc-400">
          Verified identifiers from{" "}
          <code className="rounded bg-zinc-900 px-1.5 py-0.5 text-xs text-zinc-300">GET /api/v1/sensors</code>. No
          geographic coordinates or road names are served by the backend, so no map is rendered.
        </p>
      </div>

      <div className="relative max-w-md">
        <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-zinc-500" aria-hidden="true" />
        <input
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Filter by sensor ID…"
          aria-label="Filter sensors by ID"
          className="w-full rounded-md border border-zinc-700 bg-zinc-950 py-2 pl-9 pr-3 text-sm text-zinc-100 placeholder:text-zinc-500 focus:border-sky-500 focus:outline-none"
        />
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

      <div className="text-xs text-zinc-400">
        {loading ? "Loading sensors…" : `Showing ${filtered.length} of ${sensorIds.length} sensors`}
      </div>

      <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4">
        {filtered.map((id) => (
          <Link
            key={id}
            to={`/forecasting?sensor=${encodeURIComponent(id)}`}
            className="flex items-center justify-between rounded-md border border-zinc-800 bg-zinc-900/60 px-3.5 py-2.5 text-sm font-mono text-zinc-200 transition-colors hover:border-sky-600/70 hover:bg-zinc-900"
          >
            <span>{id}</span>
            <ArrowRight className="h-3.5 w-3.5 text-zinc-500" aria-hidden="true" />
          </Link>
        ))}
      </div>
    </div>
  );
}
