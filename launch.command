#!/bin/zsh
set -eu
ROOT="${0:A:h}"
cd "$ROOT"
exec /opt/homebrew/opt/python@3.12/bin/python3.12 "$ROOT/scripts/direct_run.py" "$@"
