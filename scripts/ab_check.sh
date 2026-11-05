#!/usr/bin/env bash
# A/B byte-identity check. Usage: ab_check.sh CSV_A CSV_B [RUNS_DIR_A RUNS_DIR_B]
# Exits 3 on any difference. With run dirs, they must match byte for byte
# (tracker files included), ignoring *.log (timings). Plain commands only:
# a failing command in an && list would not trip `set -e`.
set -euo pipefail
if ! cmp "$1" "$2"; then echo "A != B: $1 vs $2" >&2; exit 3; fi
if [ $# -ge 4 ]; then
  if ! diff -r -x '*.log' "$3" "$4"; then echo "A != B: run dirs $3 vs $4" >&2; exit 3; fi
fi
echo "A == B"
