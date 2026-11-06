#!/usr/bin/env bash
# D6 training: log rows on the 15 training sequences twice (A, B), require A == B
# (X, y, seq, stride, gap, is_call), then train with grouped CV, stop check and theta.
# Usage: scripts/d6_train.sh NN  -> runs/policy/rows_A.npz, runs/policy/model_NN.joblib,
#        results/d6_train_report_NN.json
set -euo pipefail
cd "$(dirname "$0")/.."
NN=$1
PY=".venv/bin/python -X faulthandler"
T="dancetrack0001 dancetrack0002 dancetrack0015 dancetrack0016 dancetrack0020 dancetrack0023 dancetrack0024 dancetrack0027 dancetrack0029 dancetrack0033 dancetrack0037 dancetrack0039 dancetrack0044 dancetrack0045 dancetrack0049"
mkdir -p runs/policy
if [ ! -f runs/policy/rows_A.npz ]; then
  for X in A B; do
    $PY -m sdb.policy_log --data data/dancetrack/train1 --dets runs/dets/train1 --seqs $T \
      --strides 12 16 24 --min-gap 9 --max-gap 16 --out runs/policy/rows_$X.npz --workers 4 \
      > runs/policy/rows_$X.log 2>&1
  done
  $PY - <<'PYEOF'
import numpy as np, sys
a, b = np.load("runs/policy/rows_A.npz"), np.load("runs/policy/rows_B.npz")
keys = sorted(a.files)
assert keys == sorted(b.files), (keys, b.files)
bad = [k for k in keys if not np.array_equal(a[k], b[k])]
print("rows A == B" if not bad else f"rows differ: {bad}")
sys.exit(1 if bad else 0)
PYEOF
fi
sha256sum runs/policy/rows_A.npz
$PY -m sdb.policy_train --rows runs/policy/rows_A.npz --out-model runs/policy/model_$NN.joblib \
  --report results/d6_train_report_$NN.json
