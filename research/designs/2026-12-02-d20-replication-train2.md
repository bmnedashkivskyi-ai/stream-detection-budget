# Design Note: D10 at stride 12 vs LK at stride 8, both fixed, gated on DanceTrack train2 (fresh)

Date: 2026-12-02 · Status: approved by the owner (calls OC-153..OC-157)
Goal: research/goal-14-replication-train2.md (direction 1 of K = 1, "D20")

## Hypothesis
On DanceTrack train2 (every sequence of train2.zip, never used in this
project), with the torchvision Faster R-CNN R50-FPN v2 detector (COCO
person), the D10 carrier (configs/d10_attempt01.json, MobileNetV3-Large-FPN
light detector on every non-call frame) at a fixed stride of 12 (all 12
phases), against the LK tracker at a fixed stride of 8 (all 8 phases),
per-sequence phase means:
1. is not worse on HOTA by more than one point (paired bootstrap 95% CI
   lower bound of the mean difference > −1);
2. has no more identity switches on average.
These are the G-0018 and G-0019 bars of Goal 07 (SportsMOT val).

## Grounding: what was actually read or run
- research/gates/G-0018.toml, G-0019.toml: metric text, bars, the 45
  SportsMOT val sequences, seed 20261110.
- scripts/d19_val.sh: the gate-run pattern (Gate-committed check, clean
  sdb/ and configs/, manifest check of the caches, A and B passes,
  `scripts/ab_check.sh`, meta check, `D19_RESUME=1`).
- scripts/d10_caches.sh: expensive and light caches computed twice and
  compared by `sdb.compare_dets` (box 0.01 px, score 1e-4); SportsMOT
  paths only.
- sdb/run_schedules.py: schedules stride4, stride8, stride12, stride16;
  every phase of a stride runs by itself.
- Hugging Face API listing of noahcao/dancetrack (2026-12-02): train2.zip,
  3,299,320,948 B, LFS sha256
  f676e8c6ac2a2d7566f1702d588311eafd4c90cc5416bb70f36a192d1e365af4. Not
  downloaded yet; no run of any kind on it.

## My calls
- OC-153 (data): the Orchestrator downloads train2.zip to
  data/raw/train2.zip, checks the sha256 above, unpacks to
  data/dancetrack/train2/, and records in data_manifest/README.md the
  checksum, the sorted sequence list and the frame count per sequence
  (from seqinfo.ini) before the gates are committed. Nothing else is read
  from the data before the gates.
- OC-154 (caches): `scripts/d20_caches.sh`: refuses unless G-0047 and
  G-0048 have Gate-committed headings in research/LEDGER.md; builds
  runs/dets/train2 (expensive) and runs/dets_light/train2 (light, model
  mobilenet_v3_large_fpn), each twice (A, and B in `<dir>_check`), compares
  A with B by `sdb.compare_dets`, exits non-zero on a mismatch, and prints
  `sha256sum` lines for the A files, which the Orchestrator appends to
  data_manifest/README.md as `<sha256>  runs/dets/train2/<seq>.npz` and
  `<sha256>  runs/dets_light/train2/<seq>.npz` (one line per file, the only
  format; retro item 5).
- OC-155 (gate modes): `G-0047 CAND BASE` and `G-0048 CAND BASE` in
  sdb/gate_stats.py: CAND = results/d20_train2_d10.csv (stride12, phases
  0..11), BASE = results/d20_train2_lk8.csv (stride8, phases 0..7), the
  train2 sequences listed in data_manifest/README.md (N of them);
  per-sequence phase means; G-0047 = 2.5th percentile of 10,000 bootstrap
  means of the HOTA differences (numpy default_rng(20261202), each draw
  `rng.integers(0, N, N)`); G-0048 = mean IDSW difference. Sentinels −1e9
  (G-0047) / +1e9 (G-0048) unless both files have exactly the listed
  sequences with exactly the expected phases. Synthetic-fixture tests only.
- OC-156 (gate run): `scripts/d20_train2.sh`, as scripts/d19_val.sh with
  data/dancetrack/train2, the train2 caches, arms lk8_A, lk8_B
  (`--tracker lk --schedules stride8`) and d10_A, d10_B (`--tracker light
  --carrier-config configs/d10_attempt01.json --light-dets
  runs/dets_light/train2 --schedules stride12`), `--workers 4`,
  `taskset -c 0-6,8-11`, A == B per arm, `D20_RESUME=1`. A mismatch gives
  no result: the run stops and the owner decides.
- OC-157 (reported, not gated): expensive calls per sequence (from the
  CSVs), MOTA, DetA and AssA differences with bootstrap CIs, by a
  diagnostic after the gate evaluation, in the outcome note.

## Iteration budget
None: both arms are fixed in advance (owner Ruling 2026-12-02, no dev
attempts). The run on DanceTrack train2 is the only run.

## Proposed gates (DanceTrack train2; per sequence, 12-phase mean of D10 − 8-phase mean of LK stride 8)
- G-0047 (HOTA): paired bootstrap 95% CI lower bound of the mean
  difference > −1 (seed 20261202).
- G-0048 (identity): mean IDSW difference ≤ 0.
- Bars from the owner's Goal 14 Ruling (the Goal 07 bars). Calls, MOTA,
  DetA and AssA reported, not gated.

## Scope of claim
A pass of both licenses: "on DanceTrack train2 (N sequences, first use),
with these detectors, the D10 light carrier at stride 12 is not worse than
LK at stride 8 by more than one HOTA point (CI lower bound) and has no more
identity switches on average, as on SportsMOT val in Goal 07". It does not
license claims about compute or speed, other strides, detectors or
datasets, or why.

## Non-goals
- Tuning either arm; other strides; detector time (Goal 13 covered it).

## Named risk
On DanceTrack, D9 (no veto) met the same HOTA bar against LK stride 8 only
by a margin inside noise (G-0017); D10 may fail the HOTA gate here, and the
answer is then negative for this domain.

## Other risks
- Fewer sequences than SportsMOT val (45) widen the CI.
- train2 may hold sequences whose crowding differs from train1 and val.
