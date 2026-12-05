#!/usr/bin/env bash
# One command: download missing inputs, run the pipeline, tests, executed notebook.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/derived outputs/tables outputs/figures
python src/00_download.py
python make_notebook.py
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 41B_pipeline.ipynb
jupyter nbconvert --to script 41B_pipeline.ipynb
