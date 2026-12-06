#!/bin/sh
set -eu
cd "$(dirname "$0")"
python3.11 -m venv .venv
if [ ! -f .venv/.installato ]; then
  .venv/bin/python -m pip install -r requirements.txt
  touch .venv/.installato
fi
exec .venv/bin/python pointing_studio_v43.py
