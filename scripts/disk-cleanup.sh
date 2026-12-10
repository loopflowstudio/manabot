#!/bin/bash
# Reclaim disposable Manabot and Etude caches/runs using macOS's stdlib Python.
set -eu
exec /usr/bin/python3 "$(dirname "$0")/disk_cleanup.py" "$@"
