#!/usr/bin/env bash
# D22: segment-DP call-timing oracle vs fixed stride (LK carrier) on DanceTrack train1 (20 sequences, dev).
# Refuses to run unless research/LEDGER.md has the heading "Direction-opened · D22:" and sdb/, configs/ are
# clean; nothing is read or made before that. Before any run the detection caches runs/dets/train1/<seq>.npz
# are checked with sha256sum -c against data_manifest/d22_train1_dets.sha256 (20 lines).
# Passes, one at a time, each run twice (A, B) with A == B required:
#   1. sdb.oracle  --gmax 64 --budgets 8 12 16 -> runs/d22/oracle_A, runs/d22/check/oracle_B; diff -r (exit 3)
#      results/d22_oracle_summary.csv (+ .meta.json), results/d22_oracle_schedules.json  from oracle_A
#   2. run_schedules lk stride8 stride12 stride16 -> results/d22_stride_dev.csv (20 x 36 = 720 rows)
#   3. run_schedules lk oracle8 oracle12 oracle16 -> results/d22_oracle_dev.csv (20 x 3 = 60 rows)
# Prints no metric value, only checksums. Logs runs/d22/*.log. At most 4 workers, off vCPU 7.
# D22_RESUME=1 after a crash: passes 2-3 that have <runs>.state/fingerprint.json are resumed with
#   run_schedules --resume; pass 1 (both oracle passes) is skipped
#   when oracle_A and check/oracle_B meta.json exist, diff -r of the two dirs passes and the results copies
#   cmp equal to oracle_A; otherwise it reruns whole.
# D22_SMOKE=1: dancetrack0027 only, everything under runs/scratch/d22_smoke/ (results files too);
#   rows 36 and 3. The guard still applies.
set -euo pipefail
cd "$(dirname "$0")/.."
grep -qE "^## .*Direction-opened · D22:" research/LEDGER.md \
  || { echo "research/LEDGER.md has no 'Direction-opened · D22:' heading; refusing" >&2; exit 5; }
git diff --quiet HEAD -- sdb configs && [ -z "$(git status --porcelain -- sdb configs)" ] \
  || { echo "sdb/ or configs/ dirty; commit first" >&2; exit 5; }
echo "HEAD $(git rev-parse HEAD)"
PY=".venv/bin/python -X faulthandler"
DETS=runs/dets/train1; MAN=data_manifest/d22_train1_dets.sha256
if [ "${D22_SMOKE:-}" = 1 ]; then
  SEQS=dancetrack0027; R=runs/scratch/d22_smoke; RES=$R/results; ROWS_S=36; ROWS_O=3
  grep -E "^[0-9a-f]{64}  $DETS/dancetrack0027\.npz\$" "$MAN" | sha256sum -c --quiet - \
    || { echo "$DETS/dancetrack0027.npz: sha256 mismatch or no line in $MAN (before any run)" >&2; exit 7; }
else
  SEQS=$(ls data/dancetrack/train1 | LC_ALL=C sort | tr '\n' ' '); R=runs/d22; RES=results; ROWS_S=720; ROWS_O=60
  [ "$(echo $SEQS | wc -w)" -eq 20 ] || { echo "need 20 train1 sequences in data/dancetrack/train1" >&2; exit 4; }
  [ "$(grep -cE "^[0-9a-f]{64}  $DETS/dancetrack[0-9]{4}\.npz\$" "$MAN")" -eq 20 ] \
    || { echo "$MAN: need exactly 20 lines '<sha256>  $DETS/<seq>.npz'" >&2; exit 7; }
  for q in $SEQS; do grep -qE "  $DETS/$q\.npz\$" "$MAN" || { echo "$MAN: no line for $q" >&2; exit 7; }; done
  sha256sum -c --quiet data_manifest/d22_train1_dets.sha256 \
    || { echo "train1 detection caches differ from $MAN (before any run)" >&2; exit 7; }
fi
echo "train1 caches $DETS: sha256 = $MAN"
C=$R/check; mkdir -p "$RES" "$C"
SUM=$RES/d22_oracle_summary.csv; SCH=$RES/d22_oracle_schedules.json
OUT_S=$RES/d22_stride_dev.csv; OUT_O=$RES/d22_oracle_dev.csv
oracle_pass() { # $1 out dir
  rm -rf "${1:?}" "$1.log"
  taskset -c 0-6,8-11 $PY -m sdb.oracle --data data/dancetrack/train1 --dets $DETS --seqs $SEQS \
    --out-dir "$1" --gmax 64 --budgets 8 12 16 --workers 4 >> "$1.log" 2>&1 \
    || { tail -20 "$1.log" >&2; exit 1; }
}
resume_flag() { # $1 runs dir; prints --resume (and keeps the dir) or clears the dir
  if [ "${D22_RESUME:-}" = 1 ] && [ -f "$1.state/fingerprint.json" ]; then
    echo "resume $1" >&2; echo --resume
  else
    rm -rf "${1:?}" "$1.state" "$1.log"
  fi
}
run_arm() { # $1 runs dir, $2 out csv, $3 expected rows, $4... schedule and schedule arguments
  local runs=$1 out=$2 rows=$3 R
  shift 3
  R=$(resume_flag "$runs")
  taskset -c 0-6,8-11 $PY -m sdb.run_schedules --data data/dancetrack/train1 --seqs $SEQS \
    --tracker lk --dets $DETS "$@" --runs "$runs" --out "$out" --workers 4 $R >> "$runs.log" 2>&1 \
    || { tail -20 "$runs.log" >&2; exit 1; }
  test "$(($(wc -l < "$out")-1))" -eq "$rows" \
    || { echo "$out: expected $rows rows" >&2; exit 1; }
}
pass1_done() { # D22_RESUME=1 only: both oracle passes finished, agree, and the results copies are from oracle_A
  [ "${D22_RESUME:-}" = 1 ] && [ -f $R/oracle_A/meta.json ] && [ -f $C/oracle_B/meta.json ] \
    && diff -r -q $R/oracle_A $C/oracle_B > /dev/null \
    && cmp -s $R/oracle_A/summary.csv $SUM && cmp -s $R/oracle_A/schedules.json $SCH \
    && cmp -s $R/oracle_A/meta.json $SUM.meta.json
}
if pass1_done; then
  echo "resume: pass 1 complete (A == B, results copies match oracle_A)" >&2
else
  oracle_pass $R/oracle_A
  oracle_pass $C/oracle_B
  diff -r $R/oracle_A $C/oracle_B || { echo "A != B: oracle outputs" >&2; exit 3; }
  cp $R/oracle_A/summary.csv $SUM; cp $R/oracle_A/schedules.json $SCH; cp $R/oracle_A/meta.json $SUM.meta.json
fi
run_arm $R/stride_A $OUT_S $ROWS_S --schedules stride8 stride12 stride16
run_arm $R/stride_B $C/d22_stride_dev_B.csv $ROWS_S --schedules stride8 stride12 stride16
scripts/ab_check.sh $OUT_S $C/d22_stride_dev_B.csv $R/stride_A $R/stride_B
run_arm $R/oracle_arms_A $OUT_O $ROWS_O --schedules oracle8 oracle12 oracle16 --oracle-calls $SCH
run_arm $R/oracle_arms_B $C/d22_oracle_dev_B.csv $ROWS_O --schedules oracle8 oracle12 oracle16 --oracle-calls $SCH
scripts/ab_check.sh $OUT_O $C/d22_oracle_dev_B.csv $R/oracle_arms_A $R/oracle_arms_B
sha256sum $OUT_S $OUT_O $SUM $SCH $SUM.meta.json
echo "d22: A == B (oracle tables, stride arm, oracle arm); git commit $(git rev-parse HEAD)"
