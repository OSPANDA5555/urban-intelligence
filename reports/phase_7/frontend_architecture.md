# Phase 7 — Frontend Architecture

## Overview
The Urban Intelligence Phase 7 dashboard is a React + Vite + TypeScript (`strict` mode) + Tailwind CSS v4 single-page application in `frontend/`. It connects directly to the Phase 6 FastAPI backend and enforces strict honesty, security, and accessibility defaults.

## Structure
```
frontend/
├── .env.example          # VITE_API_BASE_URL=http://127.0.0.1:8000 (only env var)
├── .nvmrc                # Node version pin
├── index.html
├── package.json          # Pinned deps & scripts (dev, build, preview, typecheck, test)
├── package-lock.json
├── tsconfig.json         # strict: true
├── vite.config.ts        # Dev proxy (/api, /health, /ready -> 127.0.0.1:8000) + Vitest jsdom
├── src/
│   ├── api/schemas.ts    # Zod runtime schemas + SPEED_UNIT_LABEL
│   ├── services/api.ts   # Centralized fetch client (AbortController, timeouts, error mapping)
│   ├── hooks/useBackendStatus.ts  # 3-state polling (ready/not_ready/unreachable), pauses when hidden
│   ├── components/
│   │   ├── common/CongestionBadge.tsx
│   │   ├── dashboard/MetricCard.tsx
│   │   ├── dashboard/ForecastChart.tsx
│   │   └── layout/{Sidebar.tsx, Header.tsx, MainLayout.tsx}
│   ├── pages/{Dashboard.tsx, Forecasting.tsx, Sensors.tsx, ModelInformation.tsx}
│   ├── App.tsx
│   ├── main.tsx
│   ├── index.css
│   └── vite-env.d.ts
└── tests/
    ├── setup.ts
    ├── schemas.test.ts
    ├── api.test.ts
    └── components.test.tsx
```

## Key Design Decisions
- **Historical replay, not live:** Every data view explicitly labels the dataset and forecasts as historical replay from the METR-LA validation split.
- **Unverified speed unit:** Neither `metr-la.h5` nor the API embeds an explicit unit (`mph` vs `km/h`). All axes, tooltips, and cards display `speed units (unverified)`.
- **No timezone shifting:** Dataset timestamps are displayed verbatim as strings from the API (never parsed with JS `Date`), labeled `"timestamps as provided, timezone not verified"`.
- **Nulls as gaps:** Missing readings in Recharts use `connectNulls={false}` and are never plotted as zero.
- **No client-side thresholds:** Congestion categories (`low`, `moderate`, `high`, `severe`) come solely from the backend alongside the basis note (`dataset-relative, not an official traffic standard`) and threshold version (`v1-phase5-train95`).
- **Colorblind-safe badges:** Congestion is conveyed with text + icon + color, never color alone.
- **Security:** No secrets in `VITE_*` variables, no `localStorage`, no `dangerouslySetInnerHTML`. All API strings render as plain React text.
