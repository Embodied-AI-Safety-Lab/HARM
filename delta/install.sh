#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
"${PYTHON:-python3.10}" -I -m venv .venv
.venv/bin/python -I -m pip install --disable-pip-version-check --only-binary=:all: -r requirements.lock
.venv/bin/python -I -m pip check
