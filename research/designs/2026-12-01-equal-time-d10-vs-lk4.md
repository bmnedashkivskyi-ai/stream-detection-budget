# Design Note: D10 at stride 12 vs LK at stride 4, at about the same detector time, gated on DanceTrack val

Date: 2026-12-01 · Status: approved by the owner after one builder-check round (calls OC-149..OC-152)
Goal: research/goal-13-equal-compute.md (direction 1 of K = 1, "D19")

## Hypothesis
On DanceTrack val (25 sequences, third use), with the torchvision Faster
R-CNN R50-FPN v2 detector (COCO person), the D10 carrier
(configs/d10_attempt01.json, MobileNetV3-Large-FPN light detector on every
non-call frame) at a fixed stride of 12 (all 12 phases), against the LK
tracker at a fixed stride of 4 (all 4 phases), per-sequence phase means:
1. has a higher HOTA (paired bootstrap 95% CI lower bound of the mean
   difference > 0);
2. has no more identity switches on average.

## Grounding: what was actually read or run
- research/diagnostics/g13_equal_time_stride.py (dev, exploratory): D10 at
  stride 12 an exploratory 16.604 ms of detector time per frame, LK at
  stride 4 an exploratory 16.562 ms (SportsMOT train caches, the G-0044
  definition).
- sdb/run_schedules.py: `STRIDES = {"stride8": 8, "stride12": 12,
  "stride16": 16}`; `stride_schedule(k, phase)` in sdb/trigger.py builds
  any stride. The CLI rejects other schedule names.
- DanceTrack val: 25 sequences in data/dancetrack/val, caches runs/dets/val
  and runs/dets_light/val (light model mobilenet_v3_large_fpn), sha256 in
  data_manifest/README.md. Results already on this split:
  results/d7_val_gate.csv (LK stride 8 and 12, the D7 policy) and
  results/d9_val_gate.csv (D9, configs/d9_attempt01.json, no veto). No D10
  and no stride-4 run.

## My calls (decisions-log OC-149..OC-152)
- OC-149: add `"stride4": 4` to `STRIDES` and to the `--schedules` choices
  and the carriers' allowed-schedule messages; no other change. Golden
  tests: every existing schedule and carrier unchanged; a stride-4
  schedule's calls are frame 1 plus every 4th frame from its phase, as
  stride 8.
- OC-150: gate modes `G-0045 CAND BASE` and `G-0046 CAND BASE` in
  sdb/gate_stats.py: CAND = results/d19_val_d10.csv (stride12, 12 phases),
  BASE = results/d19_val_lk4.csv (stride4, 4 phases), the 25 DanceTrack
  val sequences; per-sequence phase means; G-0045 = paired bootstrap 95%
  CI lower bound of the mean HOTA difference (10,000 draws, seed
  20261125); G-0046 = mean IDSW difference. Sentinels −1e9 / +1e9 unless
  both files have the 25 sequences with exactly the expected phases.
- OC-151: `scripts/d19_val.sh`: refuses unless G-0045 and G-0046 are
  committed with Gate-committed entries in research/LEDGER.md and sdb/ is
  clean; checks the DanceTrack val caches against data_manifest/README.md;
  arms lk4_A, lk4_B (`--tracker lk --schedules stride4`) and d10_A, d10_B
  (`--tracker light --carrier-config configs/d10_attempt01.json
  --light-dets runs/dets_light/val --schedules stride12`); `--workers 4`,
  `taskset -c 0-6,8-11`; A == B for each arm (`scripts/ab_check.sh`);
  `D19_RESUME=1` resumes.
- OC-152: detector time per frame for both arms (the G-0044 definition,
  DanceTrack val caches) is computed after the run by a diagnostic and
  reported in the outcome note, not gated.

## Builder-check answers (my calls, settled from the code and the D17/D18 conventions)
- Phases: `run_schedules` runs every phase of a stride schedule by itself
  (`list(range(STRIDES[schedule]))`, sdb/run_schedules.py:48), so stride12
  gives 12 phases and stride4 gives 4; the script passes no phase list.
- Files: the usual results CSV (schedule, phase, seq, calls, frames, HOTA,
  DetA, AssA, MOTA, IDF1, IDSW; HOTA as TrackEval reports it) with meta and
  timing files. The gate modes reuse `_hota_by_phase` and `_ci_lower`
  (sdb/gate_stats.py); the bootstrap unit is the per-sequence phase mean,
  resampled over the 25 sequences.
- Gates and Ledger: the Orchestrator commits G-0045 and G-0046 and their
  Gate-committed entries before Task 1 (research-gate); implementers never
  write research/.
- Tests: synthetic fixtures only (sentinels, seed determinism, CAND − BASE
  sign, phase counts 12 and 4); no dry run on any existing val file.
- Detector time (OC-152): g13_equal_time_stride.py re-pointed at the
  DanceTrack val caches, per sequence; D10's light frames from the timing
  file's `light_frames` (recorded by the light carrier since D18), LK
  stride 4's calls from its CSV.
- Runs: the four passes run one after another (lk4_A, lk4_B, d10_A,
  d10_B), each `--workers 4` under `taskset -c 0-6,8-11`, as the D17 and
  D18 scripts; `scripts/ab_check.sh` as they call it.
- A == B: byte-identical CSV and tracker files. A host crash is resumed
  (`D19_RESUME=1`); a mismatch gives no result: the run stops and the owner
  decides.

## Iteration budget
None: both arms are fixed in advance (owner Ruling 2026-12-01, no dev
attempts). The run on DanceTrack val is the only run.

## Proposed gates (DanceTrack val; per sequence, 12-phase mean of D10 − 4-phase mean of LK stride 4)
- G-0045 (HOTA): paired bootstrap 95% CI lower bound of the mean
  difference > 0 (seed 20261125).
- G-0046 (identity): mean IDSW difference ≤ 0.
- Bars from the owner's Goal 13 Ruling. MOTA, DetA, AssA and detector time
  reported, not gated.

## Scope of claim
A pass of both licenses: "on DanceTrack val (25 sequences, third use),
with these detectors, the D10 light carrier at stride 12 has a higher mean
HOTA (CI lower bound above 0) and no more identity switches on average
than LK at stride 4; on SportsMOT train cached timings the two spend about
the same detector time per frame, and on DanceTrack val their times are
<as reported>". It does not license claims about end-to-end speed, other
hardware, other strides or detectors, other datasets, or why.

## Non-goals
- Tuning either arm; any other stride for LK.

## Named risk
Three times as many expensive calls may beat the light detector on
DanceTrack, where D9 only met the non-inferiority bar against LK at
stride 8 by a margin inside noise; the HOTA gate fails and the answer is
negative.

## Other risks
- The detector-time equality holds on SportsMOT train timings; on
  DanceTrack val it is only reported.
- DanceTrack val is in its third use, and D9's result on it is known.
