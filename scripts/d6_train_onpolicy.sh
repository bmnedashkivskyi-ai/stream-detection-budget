#!/usr/bin/env bash
# D6 attempt 07 training: log rows on the 15 training sequences under the attempt-03
# policy itself, twice (A, B), require A == B, then train on stride rows + policy rows.
# Usage: scripts/d6_train_onpolicy.sh POLICY_CONFIG NN
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=$1; NN=$2
PY=".venv/bin/python -X faulthandler"
T="dancetrack0001 dancetrack0002 dancetrack0015 dancetrack0016 dancetrack0020 dancetrack0023 dancetrack0024 dancetrack0027 dancetrack0029 dancetrack0033 dancetrack0037 dancetrack0039 dancetrack0044 dancetrack0045 dancetrack0049"
for X in A B; do
  $PY -m sdb.policy_log --data data/dancetrack/train1 --dets runs/dets/train1 --seqs $T \
    --policy-config $CFG --min-gap 9 --max-gap 16 --out runs/policy/onpolicy_${NN}_$X.npz --workers 4 \
    > runs/policy/onpolicy_${NN}_$X.log 2>&1
done
$PY - "$NN" <<'PYEOF'
import numpy as np, sys
nn = sys.argv[1]
a, b = np.load(f"runs/policy/onpolicy_{nn}_A.npz"), np.load(f"runs/policy/onpolicy_{nn}_B.npz")
bad = [k for k in sorted(a.files) if not np.array_equal(a[k], b[k])]
print("on-policy rows A == B" if not bad else f"on-policy rows differ: {bad}")
sys.exit(1 if bad else 0)
PYEOF
sha256sum runs/policy/rows_A.npz runs/policy/onpolicy_${NN}_A.npz
$PY -m sdb.policy_train --rows runs/policy/rows_A.npz runs/policy/onpolicy_${NN}_A.npz \
  --out-model runs/policy/model_$NN.joblib --report results/d6_train_report_$NN.json
