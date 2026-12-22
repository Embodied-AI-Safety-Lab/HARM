#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME
"${PYTHON:-python3}" -I -m venv .venv
.venv/bin/python -I -m pip install --no-compile --disable-pip-version-check --only-binary=:all: -r requirements.lock
.venv/bin/python -I -m pip check
