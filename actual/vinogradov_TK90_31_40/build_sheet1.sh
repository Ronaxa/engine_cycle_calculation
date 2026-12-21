#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
root="$(cd ../.. && pwd)"
exec "${SHEET_PYTHON:-$root/.venv-sheet1/bin/python}" export_blades_cdw.py
