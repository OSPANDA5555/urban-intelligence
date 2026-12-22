# Urban Intelligence

AI-powered traffic forecasting and urban intelligence platform.

Currently through **Phase 8: Data Ingestion, Replay Forecasting and Traffic Intelligence**.

## Project Structure

```text
urban-intelligence/
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
├── notebooks/
├── src/
│   ├── data/
│   ├── preprocessing/
│   ├── features/
│   ├── models/
│   └── utils/
├── tests/
├── configs/
│   └── config.yaml
├── docs/
├── requirements.txt
├── .gitignore
├── README.md
└── main.py
```

## Setup (macOS / Linux)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Phase 1 Commands

Check dataset status:

```bash
python main.py status
```

Run data acquisition (downloads verified direct-link sensor metadata and checks raw HDF5 files):

```bash
python main.py acquire
```

Run tests:

```bash
pytest -v
```

## Phase 6 & 7: Backend API & Frontend Dashboard

Start the FastAPI backend (Phase 6):

```bash
.venv/bin/uvicorn src.serving.api:app --host 127.0.0.1 --port 8000
```

Start the React + Vite dashboard (Phase 7):

```bash
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

In development, `frontend/vite.config.ts` proxies `/api`, `/health`, and `/ready` to `http://127.0.0.1:8000`. For production builds, set `VITE_API_BASE_URL` (see `frontend/.env.example`).

Frontend checks:

```bash
cd frontend
npm run typecheck
npm test
npm run build
```

## Phase 8: Ingestion Worker, Replay Mode & Traffic Intelligence

Run the separate ingestion worker process (validation split only, virtual clock, SQLite WAL storage at `data/ingestion/urban_intelligence.db`):

```bash
.venv/bin/python -m src.ingestion.run --steps 15
```

- **Operating mode:** Configured in `configs/ingestion.yaml` (`mode.active: replay`). All UI views display a persistent mode banner and label replay as `"historical replay, not live traffic"`.
- **Live provider & Pune status:** Live external ingestion is **blocked pending credentials/compatible source**; Pune forecasts are **disabled** under the 4-part compatibility gate (`reports/phase_8/pune_feasibility.md`).
- **New UI routes:** `/monitor` (Leaflet LA sensor map, keyboard-accessible table, full-network congestion, forecast verification) and `/intelligence` (median/MAD anomalies + template-based weekday/weekend patterns).
