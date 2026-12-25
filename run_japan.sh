#!/usr/bin/env bash
# Japan only. Safe to rerun: finished downloads, transcripts and your review rows are kept. See README.md.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
  echo "Setting up Python 3.11 in .venv ..."
  python3 -m venv .bootstrap
  .bootstrap/bin/pip install -q uv
  .bootstrap/bin/uv venv -q -p 3.11 .venv
fi
if [ ! -f .venv/.ready ]; then
  .bootstrap/bin/uv pip install -q -p .venv/bin/python -r requirements.txt
  touch .venv/.ready
fi
PY=.venv/bin/python

if [ "${1:-}" = "finish" ]; then
  $PY src/features.py build --stage japan
  $PY src/train.py --stage japan
  exec .venv/bin/streamlit run app.py
fi

$PY src/ingest.py approved --file "${APPROVED:-data/approved_episodes.csv}"
$PY src/features.py draft --stage japan --carry data/review_smoke.csv
echo
echo "Next: open data/review_japan.csv, fill in viable (0, 0.5 or 1) and any blank season, save as CSV."
echo "Then run: bash run_japan.sh finish"
