#!/usr/bin/env bash
# D7 training: log frame-matched call-gain rows on the 15 training sequences twice (A, B),
# require A == B (all arrays), then train with grouped CV, stop check and --theta-all.
# Usage: scripts/d7_train.sh NN  -> runs/policy/gain_{A,B}.npz, runs/policy/model_d7_NN.joblib,
#        results/d7_train_report_NN.json
set -euo pipefail
cd "$(dirname "$0")/.."
NN=$1
PY=".venv/bin/python -X faulthandler"
T="dancetrack0001 dancetrack0002 dancetrack0015 dancetrack0016 dancetrack0020 dancetrack0023 dancetrack0024 dancetrack0027 dancetrack0029 dancetrack0033 dancetrack0037 dancetrack0039 dancetrack0044 dancetrack0045 dancetrack0049"
mkdir -p runs/policy
MARK=runs/policy/gain_AB.ok
ok=0
if [ -f "$MARK" ] && [ -f runs/policy/gain_A.npz ] && [ -f runs/policy/gain_B.npz ]; then
  [ "$(cat $MARK)" = "$(sha256sum runs/policy/gain_A.npz runs/policy/gain_B.npz)" ] && ok=1
fi
if [ $ok -eq 0 ]; then
  rm -f "$MARK"
  for X in A B; do
    $PY -m sdb.gain_log --data data/dancetrack/train1 --dets runs/dets/train1 --seqs $T \
      --out runs/policy/gain_$X.npz --workers 4 > runs/policy/gain_$X.log 2>&1
  done
  $PY - <<'PYEOF'
import numpy as np, sys
a, b = np.load("runs/policy/gain_A.npz"), np.load("runs/policy/gain_B.npz")
keys = sorted(a.files)
assert keys == sorted(b.files), (keys, b.files)
bad = [k for k in keys if not np.array_equal(a[k], b[k])]
print("gain A == B" if not bad else f"gain differ: {bad}")
sys.exit(1 if bad else 0)
PYEOF
  sha256sum runs/policy/gain_A.npz runs/policy/gain_B.npz > "$MARK"   # only after A == B passed
fi
sha256sum runs/policy/gain_A.npz
$PY -m sdb.policy_train --rows runs/policy/gain_A.npz --theta-all \
  --out-model runs/policy/model_d7_$NN.joblib --report results/d7_train_report_$NN.json
