#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=../.venv/bin/python
if [ -f .venv/bin/python ]; then py=.venv/bin/python; fi
case "${1:---full}" in
  --full) exec "$py" -B main.py ;;
  --quick) exec "$py" -B main.py E11 E12 E15 ;;
  --experiment) exec "$py" -B main.py "$2" ;;
  --verify) exec "$py" -B check.py ;;
  *) exit 64 ;;
esac
