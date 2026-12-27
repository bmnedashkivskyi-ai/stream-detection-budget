#!/usr/bin/env bash
# D28 (Goal 22): D10rt = D10 stride 12 with RT-DETR boxes (0.6) as the light boxes, on the three
# external sets, twice (A == B). Every other run_schedules argument is taken from the original D10
# run's meta (OC-203); after the runs, the new metas must name the same dets, eval frames and eval GT
# as the originals, the RT-DETR cache as light dets, and configs/d28_light_rtdetr.json.
# Usage: scripts/d28_substitute.sh [set ...]   (sets: pp22 motsynth caltech; default all)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
TS="taskset -c 0-6,8-11"
CFG=configs/d28_light_rtdetr.json
R=runs/d28; C=$R/check; mkdir -p "$C" results
[ -z "$(git status --porcelain -- sdb configs scripts)" ] || { echo "sdb/configs/scripts not clean; refusing" >&2; exit 2; }
HEAD0=$(git rev-parse HEAD)
declare -A ORIG=([pp22]=results/d24_pp22_d10.csv [motsynth]=results/d26_motsynth_d10.csv [caltech]=results/d27_caltech_d10.csv)
SETS=${*:-pp22 motsynth caltech}
argv_for() { # $1 orig csv, $2 runs dir, $3 out csv: prints the run_schedules args, one per line
  $PY - "$1" "$2" "$3" "$CFG" <<'PYEOF'
import json, sys
orig, runs, out, cfg = sys.argv[1:5]
a = json.load(open(orig + ".meta.json"))["argv"][1:]
rt = a[a.index("--dets") + 1]
rep = {"--light-dets": rt, "--carrier-config": cfg, "--runs": runs, "--out": out, "--workers": "4"}
res, i = [], 0
while i < len(a):
    if a[i] == "--resume":
        i += 1; continue
    res.append(a[i])
    if a[i] in rep:
        res.append(rep[a[i]]); i += 2; continue
    i += 1
assert all(k in res for k in rep), res
print("\n".join(res))
PYEOF
}
run_one() { # $1 set, $2 A|B
  local s=$1 ab=$2 runs out
  runs=$R/${s}_$ab
  if [ "$ab" = A ]; then out=results/d28_${s}_d10rt.csv; else out=$C/d28_${s}_d10rt_B.csv; fi
  rm -rf "${runs:?}" "$runs.state" "$runs.log"
  mapfile -t ARGS < <(argv_for "${ORIG[$s]}" "$runs" "$out")
  $TS $PY -m sdb.run_schedules "${ARGS[@]}" >> "$runs.log" 2>&1 || { tail -20 "$runs.log" >&2; exit 1; }
  want=$(($(wc -l < "${ORIG[$s]}")))
  [ "$(wc -l < "$out")" -eq "$want" ] || { echo "$out: expected $want lines as ${ORIG[$s]}" >&2; exit 1; }
}
for s in $SETS; do
  [ -n "${ORIG[$s]:-}" ] || { echo "unknown set $s" >&2; exit 2; }
  run_one "$s" A
  run_one "$s" B
  scripts/ab_check.sh results/d28_${s}_d10rt.csv $C/d28_${s}_d10rt_B.csv $R/${s}_A $R/${s}_B
  $PY - "${ORIG[$s]}" results/d28_${s}_d10rt.csv $C/d28_${s}_d10rt_B.csv "$CFG" "$HEAD0" <<'PYEOF' \
    || { echo "meta mismatch for $s" >&2; exit 6; }
import hashlib, json, sys
orig, a, b, cfg, head = sys.argv[1:6]
o = json.load(open(orig + ".meta.json"))
cs = hashlib.sha256(open(cfg, "rb").read()).hexdigest()
for p in (a, b):
    m = json.load(open(p + ".meta.json"))
    ok = (m["tracker"] == "light" and m["git_commit"] == head
          and m["det_score"] == o["det_score"] and m["dets_sha256"] == o["dets_sha256"]
          and m["eval_frames_sha256"] == o["eval_frames_sha256"] and m["eval_gt_sha256"] == o["eval_gt_sha256"]
          and m["light_dets_sha256"] == o["dets_sha256"] and m["carrier_config_sha256"] == cs)
    if not ok:
        sys.exit(1)
PYEOF
  sha256sum results/d28_${s}_d10rt.csv $C/d28_${s}_d10rt_B.csv
  echo "d28 $s: A == B, inputs as ${ORIG[$s]}; git commit $HEAD0"
done
