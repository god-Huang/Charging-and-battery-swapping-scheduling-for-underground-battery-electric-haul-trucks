#!/usr/bin/env bash
# One-command reproduction of the released results (see README.md).
set -e
python src/run_experiments.py --jobs 6
python src/revision_experiments.py --jobs 6
python src/erx_revision.py --jobs 6
python src/erx_analysis.py
