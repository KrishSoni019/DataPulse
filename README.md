# DataPulse

**Dataset Quality & Preparation Platform**

DataPulse is a Python-based application for inspecting, validating, cleaning and preparing tabular datasets. The project is being developed incrementally as a portfolio project focused on practical data engineering fundamentals.

## Planned capabilities

- CSV, JSON and JSONL ingestion
- Dataset profiling and schema inspection
- Configurable validation rules
- Missing-value handling and data normalization
- Exact duplicate removal and near-duplicate review
- Outlier detection and transparent quality metrics
- CSV and Parquet exports, including rejected records
- Processing history and provenance tracking
- Interactive Streamlit dashboard

## Current milestone

Milestone 1 is implemented:

- Safe upload persistence (original files are not overwritten)
- Dataset preview
- Chunked CSV and JSONL reading
- Basic regular JSON support
- Initial ingestion tests

Regular JSON arrays are currently loaded into memory before being sliced into chunks. Use JSONL for larger newline-delimited datasets.

## Setup (Fedora / Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the application

```bash
streamlit run app.py
```

## Run tests

```bash
PYTHONPATH=src pytest -q
```

## Project structure

```text
DataPulse/
├── app.py
├── src/datapulse/       # Reusable data processing modules
├── tests/               # Automated tests
├── data/raw/            # Original uploaded files (git-ignored)
├── data/processed/      # Generated datasets (git-ignored)
├── data/reports/        # Generated reports (git-ignored)
└── requirements.txt
```

## Initial processing policy (planned)

- Missing values: fill only when a suitable strategy is selected; otherwise preserve nulls.
- Exact duplicates: remove from the cleaned output and report the count.
- Near-duplicates: flag for review; do not automatically delete.
- Invalid records: send to a rejected-records output with reasons; do not silently discard them.
- Original uploads: always preserve unchanged.

## Status

Early development — Milestone 1.
