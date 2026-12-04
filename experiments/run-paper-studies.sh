#!/usr/bin/env bash
# Run from repository root. PYTHON can select an environment with plotting extras.
set -euo pipefail
python_bin="${PYTHON:-.venv/bin/python}"
for group in label-balance prediction-loss calibration-size; do
  for score in ip margin pip; do
    destination="docs/standard-studies/${group}"
    if [[ "$score" != ip ]]; then
      destination="${destination}-${score}"
    fi
    "$python_bin" -m src study "experiments/study-${group}.yaml" \
      --set "conformal.methods=[{name: standard, params: {score: ${score}}}]" \
      --output-dir "$destination"
  done
done
"$python_bin" -m src study experiments/study-conformal-score.yaml
"$python_bin" -m src paper-report
