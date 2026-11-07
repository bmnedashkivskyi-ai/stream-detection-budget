# Design Note: RAFT-small dense optical flow as the box carrier at fixed stride 12

Date: 2026-11-07 · Status: approved under delegation after one builder-check round (5 questions, settled as orchestrator calls OC-077..OC-080; owner Ruling 2026-11-05 "Owner delegates closable design calls to the orchestrator"; decisions-log OC-073..OC-080)
Goal: research/goal-06-stronger-carrier.md (direction 1 of K = 2, "D8")

## Hypothesis
On DanceTrack val, with the detector on a fixed stride of 12, moving each
track's box between calls by the median of a RAFT-small dense optical flow
field (torchvision `raft_small`, `Raft_Small_Weights.C_T_V2`) inside the box,
with everything else of the LK tracker unchanged, gives per-sequence HOTA
(12-phase mean) whose paired difference to the LK tracker at stride 8
(8-phase mean) has a 95% bootstrap CI lower bound above −1.

## Grounding: what was actually read or run
- Goal 06 note; Ledger Rulings 2026-11-07 "Goal 06: stronger carrier …" and
  "Goal 06 reuses DanceTrack val".
- Code: `sdb/track.py` — `flow_box` (8×8 grid on the inner 80% of the box at
  frame scale 0.5, pyramidal LK forward and backward, median displacement,
  median pairwise-distance scale clipped to [0.8, 1.25]), `run_sequence`
  (one carrier step per frame for every track, then the schedule, IoU ≥ 0.3
  Hungarian matching, MAX_MISSES 2, tracks reported when misses == 0).
- torchvision 0.20.1 provides `raft_small` with BSD-3 code and weights URL
  https://download.pytorch.org/models/raft_small_C_T_V2-01064c6d.pth (not yet
  downloaded). DanceTrack frames are 1280×720; at scale 0.5 they are 640×360,
  divisible by 8 as RAFT needs.
- LK results on val are known from results/d7_val_gate.csv (Goal 05); dev
  results exist for 5 train1 sequences only (results/d5_dev_base.csv).
- Not run: RAFT on any frame.

## The carrier — my calls, OC-073, OC-074
- Flow: RAFT-small on consecutive frames t−1 → t at scale 0.5 (640×360 RGB,
  normalised as the weights' transforms specify), `num_flow_updates` 12, on
  CUDA with deterministic algorithms. Flow does not depend on the schedule,
  so it is computed once per sequence and cached (float16, runs/flow/<split>/
  <seq>.npy, git-ignored, sha256 recorded); every tracker run reads the
  cache. The cache is computed twice and must agree within 0.01 px (as the
  detection cache).
- Box step (`flow_box_dense`): the same 8×8 grid as `flow_box` on the inner
  80% of the box, flow sampled bilinearly at the grid points, displacement =
  median of the samples, scale = median pairwise-distance ratio of moved vs
  original points clipped to [0.8, 1.25] (as LK). Confidence = 1.0 (unused by
  fixed strides). Boxes smaller than 2 px stay put (as LK).
- Selection: `run_sequence(..., carrier="lk" | "raft", flow=...)`; with
  carrier "lk" the output stays byte-identical (golden test). Runner flag
  `--tracker raft` with `--flow-cache DIR`.

## Dev data and base — my call, OC-075
Dev: all 20 DanceTrack train1 sequences (5 were dev and 15 training in
Goal 05; no model is trained here, so all 20 serve as dev); their
detections were all cached by the same `sdb/detect.py` (unchanged since
10aa45b). The proxy bootstrap runs over these same 20 sequences. Dev base
`results/d8_dev_base.csv`: LK stride 8 (8 phases) and LK stride 12 (12
phases) on the 20 sequences, duplicate runs. LK every frame not needed.

## Iteration budget — my call, OC-076
- N = 10 attempts, one change at a time from attempt 01 unless the logged
  reason names another base: flow scale (0.5 or 1.0), num_flow_updates,
  inner-box fraction, scale estimation on/off, median vs trimmed mean.
  Each attempt runs RAFT stride 12 (12 phases) on the 20 dev sequences, twice
  (A == B); no RAFT stride 8 runs (builder check; my call, OC-079). Flow
  scale 1.0 (4× the cache and GPU time) is tried at most once, only if the
  iteration log names flow resolution as the limit, and only after an
  estimate shows it fits the remaining GPU budget (OC-080).
- Pinning (OC-078): the carrier settings of an attempt live in
  `configs/d8_attemptNN.json`; the first attempt meeting the proxy is pinned
  by a Ledger Ruling naming G-0016, and only then is val flow computed, at
  the pinned settings. The carrier config's sha256 is recorded in the run
  meta (`carrier_config_sha256`); stride rows keep an empty config_sha256.
- Proxy (same form as the gate, on dev): lower bound of the 95% paired
  bootstrap CI (seed 20261107, 10,000 resamples) of per-sequence RAFT
  stride-12 mean − LK stride-8 mean > −1 over the 20 dev sequences. 20
  sequences instead of 5 and a CI instead of a mean (Goal 05 lesson: a
  5-sequence mean let a selected result through). First attempt meeting it
  goes to val unchanged; 10 without: `Direction-closed` negative.
- Compute per attempt: RAFT ms per frame (from the cache run) and box-step
  ms per frame, reported with the detector's 47–49 ms per call from the D1
  Design Note.

## Named risk
At occlusions and crossings (frequent in DanceTrack) the flow inside a box
follows the front dancer, so the boxes of two crossing dancers move
together and identities swap at the next call, as with LK; RAFT's denser,
more accurate flow then does not help where LK fails most. We would see
AssA no better than LK's at the same stride and a DetA gain that is too
small to close the stride-12-to-stride-8 gap.

## Proposed Gate (committed with the plan, before attempt 1)
G-0016: raw files results/d8_val_gate.csv (RAFT carrier, the pinned carrier
config: stride12 phases 0..11 only) and
results/d7_val_gate.csv (LK: stride8 phases 0..7, committed in Goal 05).
Per val sequence: T = mean HOTA of the 12 RAFT stride12 rows, S8 = mean HOTA
of the 8 LK stride8 rows; d = T − S8 ordered by sequence name; 10,000
paired bootstrap resamples with `numpy.random.default_rng(20261107)`;
value = 2.5th percentile of the resampled means; pass if > −1; value
−1000000000.0 unless results/d8_val_gate.csv has exactly 25 sequences with
exactly 12 stride12 rows (phases 0..11) each and results/d7_val_gate.csv has
the same 25 sequences with exactly 8 stride8 rows (phases 0..7) each; other
rows in either file do not enter the value (builder check; OC-079).

## Scope of claim
A pass licenses: "on DanceTrack val (used a second time), with this
detector at a fixed stride of 12, a RAFT-small dense-flow box carrier is
not worse than the LK tracker at a fixed stride of 8 by more than 1 HOTA
point (95% CI lower bound), at a measured carrier cost of X ms per frame".
It does not license net compute savings (RAFT's cost is reported, not
gated), other flows, detectors, benchmarks, strides, or adaptive schedules.

## Non-goals
- Changing association, track life or the detector.
- Training or fine-tuning RAFT.
