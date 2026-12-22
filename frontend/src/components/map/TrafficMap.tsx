import { useEffect, useRef } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import type { TrafficObservation } from "../../api/trafficSchemas";

interface Props {
  observations: TrafficObservation[];
  selectedSensorId: string | null;
  onSelect: (sensorId: string) => void;
}

// Colorblind-safe palette aligned with CongestionBadge (always paired with text/icon in UI).
const CATEGORY_COLORS: Record<string, string> = {
  low: "#10b981",       // emerald
  moderate: "#0ea5e9",  // sky
  high: "#f59e0b",      // amber
  severe: "#e11d48",    // rose
  unavailable: "#71717a", // zinc/grey
};

export function TrafficMap({ observations, selectedSensorId, onSelect }: Props) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const layerRef = useRef<L.LayerGroup | null>(null);
  const hasFitBoundsRef = useRef(false);

  const located = observations.filter(
    (o) => typeof o.latitude === "number" && typeof o.longitude === "number"
  );
  const hasLocated = located.length > 0;

  useEffect(() => {
    if (!hasLocated || !containerRef.current || mapRef.current) return;
    const map = L.map(containerRef.current, {
      scrollWheelZoom: true,
    });
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
      maxZoom: 18,
    }).addTo(map);
    layerRef.current = L.layerGroup().addTo(map);
    mapRef.current = map;

    return () => {
      map.remove();
      mapRef.current = null;
      layerRef.current = null;
      hasFitBoundsRef.current = false;
    };
  }, [hasLocated]);

  useEffect(() => {
    const map = mapRef.current;
    const group = layerRef.current;
    if (!map || !group) return;
    group.clearLayers();

    if (located.length === 0) return;
    const latLngs: [number, number][] = [];

    located.forEach((o) => {
      const lat = o.latitude!;
      const lon = o.longitude!;
      latLngs.push([lat, lon]);
      const cat = o.congestion.category ?? "unavailable";
      const color = CATEGORY_COLORS[cat] ?? CATEGORY_COLORS.unavailable;
      const isSelected = o.segment_id === selectedSensorId;

      const marker = L.circleMarker([lat, lon], {
        radius: isSelected ? 8 : 5.5,
        color: isSelected ? "#ffffff" : "#18181b",
        weight: isSelected ? 2 : 1,
        fillColor: color,
        fillOpacity: 0.9,
      });
      marker.on("click", () => onSelect(o.segment_id));
      marker.bindTooltip(
        `${o.segment_id} · ${o.speed !== null ? o.speed.toFixed(1) : "missing"} (${cat})`,
        { direction: "top" }
      );
      marker.addTo(group);
    });

    if (!hasFitBoundsRef.current && latLngs.length > 0) {
      map.fitBounds(L.latLngBounds(latLngs), { padding: [20, 20] });
      hasFitBoundsRef.current = true;
    }
  }, [located, selectedSensorId, onSelect]);

  if (located.length === 0) {
    return (
      <div className="flex h-80 items-center justify-center rounded-lg border border-dashed border-zinc-800 bg-zinc-900/40 text-sm text-zinc-400">
        Verified sensor coordinates unavailable. No map markers rendered.
      </div>
    );
  }

  return (
    <div className="space-y-2">
      <div
        ref={containerRef}
        className="h-[420px] w-full overflow-hidden rounded-lg border border-zinc-800 bg-zinc-950"
        aria-label="Los Angeles METR-LA sensor traffic map"
      />
      <p className="text-[11px] text-zinc-400">
        Coordinates from plain metadata CSV (DCRNN repo, license status: unclear). Bounds computed from data;
        zero invented locations. Tiles &copy; OpenStreetMap contributors. Use the keyboard-accessible table below as an alternative.
      </p>
    </div>
  );
}
