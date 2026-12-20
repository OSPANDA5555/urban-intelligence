# Urban Intelligence

AI-powered traffic forecasting and urban intelligence platform.

Currently in **Phase 1: Project Foundation and Dataset Exploration**.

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
