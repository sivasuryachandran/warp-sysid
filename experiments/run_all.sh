#!/usr/bin/env bash
# Reproduce every table and figure in the README (about 35-45 min on a laptop CPU, most of it sweeps.py).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
$PY validation.py
$PY gradient_check.py
$PY calibrate_pendulum.py
$PY calibrate_contact.py
$PY fisher.py
$PY identifiability.py
$PY calibrate_cartpole.py
$PY controller_sensitivity.py
$PY model_mismatch.py
$PY sweeps.py
$PY one_trajectory.py
