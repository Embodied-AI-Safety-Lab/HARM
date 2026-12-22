#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if ! test -x .venv/bin/python; then
  echo 'Install the locked dependencies with PYTHON=python3.10 bash install.sh first.' >&2
  exit 1
fi
.venv/bin/python -B tests/distribution.py
bash run.sh --demo
bash run.sh --full --jobs "${JOBS:-8}"
bash delta/run.sh --full
bash verify.sh --scoped
bash delta/run.sh --verify
.venv/bin/python -B tests/smoke.py
.venv/bin/python -B tests/outcomes.py
