# Urban Intelligence

AI-powered traffic forecasting and urban intelligence platform.

Currently through **Phase 7: Interactive Dashboard and Frontend Development**.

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
