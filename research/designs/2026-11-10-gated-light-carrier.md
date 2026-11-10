# Design Note: ambiguity-gated light-detector carrier at fixed stride 12 on SportsMOT

Date: 2026-11-10 · Status: approved under delegation after one builder-check round (6 questions: 2 to the owner — identity bar and pin rule, Ledger Ruling 2026-11-10 "Goal 07 D10: identity bar and robust pin rule"; 4 settled as orchestrator calls OC-089..OC-092)
Goal: research/goal-07-robust-light-carrier.md (direction 1 of K = 2, "D10")

## Designed around
D9 (Goal 06) passed G-0017 on DanceTrack val by 0.03 above the bar, with
the point estimate about equal to LK stride 8, MOTA worse by 2.43 and IDSW
higher by 13.7 per sequence (research/diagnostics/G-0017_critique_output.txt).
D9 snaps a track to any light box with IoU ≥ 0.5 found by a Hungarian
assignment, including where two players overlap. There one light box can
cover both players, or a box can belong to the neighbour. D10 snaps only
where the match is unambiguous, so detection gains are kept where they are
safe and LK carries the box elsewhere.

## Hypothesis
On SportsMOT val, the setup is:
- the expensive detector (torchvision Faster R-CNN R50-FPN v2, COCO person)
  on a fixed stride of 12;
- the D9 light carrier (Faster R-CNN MobileNetV3-Large-FPN, cached on
  every frame), changed so that a track is snapped to a light box only when
  that pair is unambiguous: no other track overlaps the light box, and no
  other light box overlaps the track, at IoU ≥ `amb_iou`.

This gives:
(1) per-sequence HOTA (12-phase mean) whose paired difference to the LK
tracker at a fixed stride of 8 (8-phase mean) has a 95% bootstrap CI lower
bound above −1; and
(2) no more identity switches than LK stride 8 (the identity gate below).

## Grounding: what was actually read or run
- Goal 07 note and its Ledger Ruling 2026-11-10; Goal 06 outcome notes;
  G-0017 critique output.
- Code: `sdb/track.py` `snap_boxes` (Hungarian `match` with thr snap_iou,
  then replace or blend), `run_sequence(carrier="light")` (snap only at
  non-call frames t ≥ 2, after the LK step, over all tracks), and
  `parse_light_config` (exact key set); `sdb/detect.py --model`;
  `sdb/run_schedules.py --tracker light`; `sdb/gate_stats.py`
  (`proxy-d8`, `G-0017`); `sdb/evaluate.py` (TrackEval MotChallenge2DBox,
  GT at `<data>/<seq>/gt/gt.txt` with `seqinfo.ini`).
- SportsMOT train (format check only): 45 sequences, 28,574 frames,
  1280×720, 25 fps. gt.txt rows look like "1, 0, 83, 421, 88, 130, 1, 1, 1"
  (a space after each comma; ids start at 0). Val: 45 sequences, 26,970
  frames; its labels were not opened.
- Not run: any detector, tracker or evaluation on SportsMOT.

## The carrier — my calls (OC numbers after the builder check)
- Light step as D9: at non-call frames t ≥ 2, after LK, with light boxes
  of score ≥ `light_score` (0.5).
- New config key `amb_iou` (0 < x ≤ 1; absent means D9 behaviour, so D9
  configs stay valid and byte-identical). For each Hungarian pair (i, j)
  with IoU ≥ snap_iou, the pair is snapped only if:
  - every other track i' ≠ i has IoU(track i', light j) < amb_iou; and
  - every other light box j' ≠ j (score ≥ light_score) has
    IoU(track i, light j') < amb_iou.
  Otherwise track i keeps its LK box. Attempt 01: amb_iou 0.3 (the call
  matching threshold IOU_MATCH), snap_iou 0.5, replace.
- An appearance check may be added once within N, only if the iteration
  log shows snaps onto the wrong player that ambiguity does not catch.
  It would use the ResNet-18 `Embedder` of `sdb/appearance.py`, comparing
  the light-box crop with the track's last matched detection, under a new
  config key. Its compute would be reported.

## Data, caches and base — my calls
- Dev: all 45 SportsMOT train sequences. Gate: all 45 SportsMOT val
  sequences.
- Caches, each computed twice and compared (sdb/compare_dets tolerances),
  for train, and for val only after the pin:
  - expensive detector: runs/dets/sportsmot_<split>;
  - light detector: runs/dets_light/sportsmot_<split>.
- Dev base `results/d10_dev_base.csv`, A/B:
  - LK stride 8 (8 phases) and LK stride 12 (12 phases);
  - D9 unchanged (configs/d9_attempt01.json) at stride 12, as a reference
    for what the gate change does (not gated).
- Gate base on val, after the pin: LK stride 8 in `results/d10_val_gate.csv`
  (A/B), from the same run as the candidate, so both arms share one commit.

## Named risk
Players in SportsMOT often overlap (basketball screens, football
clusters). Ambiguity gating may then switch off most snaps exactly where
detection helps, and leave D10 near LK stride 12. That would show as a
low share of snapped tracks and HOTA near LK stride 12 on dev.

## Iteration budget
- N = 10 attempts on the 45 dev sequences, one change at a time from
  attempt 01 unless the log names another base. What is varied: amb_iou,
  snap_iou, light_score, replace/blend; at most once, the appearance check.
- Each attempt: the light carrier at stride 12 (12 phases), A/B, ≤ 4
  workers.
- Proxy, on dev, both must hold:
  (1) the lower bound of the 95% paired bootstrap CI (seed 20261110) of
  per-sequence HOTA, attempt minus LK stride 8, is > −1;
  (2) the identity proxy, in the same form as the identity gate (mean over
  the 45 dev sequences of IDSW, attempt 12-phase mean minus LK stride-8
  8-phase mean, ≤ 0);
  (3) robustness (owner Ruling): the t-interval lower bound of the same
  HOTA differences, mean − t(0.975, n − 1) · sd(ddof 1) / √n, is > −1; and
  for every single sequence left out, the bootstrap lower bound (1) on the
  remaining n − 1 sequences, same seed, is > −1.
- The first attempt meeting all three is pinned by a Ledger Ruling naming both
  gates and goes to val unchanged. If N runs out without a pass:
  `Direction-closed` negative.
- Diagnostics per attempt (exploratory, dev GT): DetA, AssA, IDSW and
  MOTA against LK stride 8 and stride 12 and against D9 unchanged; the
  share of tracks snapped per non-call frame; the share of Hungarian pairs
  vetoed by the ambiguity rule.

## Proposed Gates (committed with the plan, before attempt 1)
- G-0018 (HOTA): the statistic of G-0017 on SportsMOT val. Per sequence,
  T = mean HOTA of the 12 stride12 rows of the candidate and S8 = mean
  HOTA of the 8 LK stride8 rows, both in results/d10_val_gate.csv. 45
  sequences; 10,000 paired bootstrap resamples with
  `numpy.random.default_rng(20261110)`; value = 2.5th percentile of the
  resampled means; pass if > −1. The value is −1e9 unless all 45
  sequences have exactly 12 and 8 rows.
- G-0019 (identity; owner Ruling 2026-11-10): on the same file, per
  sequence, I12 = mean IDSW of the 12 candidate stride12 rows and I8 = mean
  IDSW of the 8 LK stride8 rows; value = mean over the 45 sequences of
  (I12 − I8), in identity switches per sequence; pass if ≤ 0. The value is
  1e9 unless all 45 sequences have exactly 12 and 8 rows. IDSW is
  TrackEval's CLEAR IDSW count per sequence, not normalised.

## Scope of claim
A pass licenses: "on SportsMOT val, with this expensive detector at a
fixed stride of 12 and a MobileNetV3-Large-FPN light detector that only
moves existing tracks where the match is unambiguous, HOTA is not worse
than the LK tracker at stride 8 by more than 1 point (95% CI lower bound),
and it makes no more identity switches per sequence on average (IDSW) than LK stride 8, at a measured light cost of X ms per
frame". It does not license claims about DanceTrack, other light
detectors, net compute savings, or adaptive schedules.

## Non-goals
- Changing the expensive detector, births, removal or call-time
  association.
- Training anything on SportsMOT.

## Builder check (one round) — settled
- Owner (Ledger Ruling 2026-11-10 "Goal 07 D10: identity bar and robust
  pin rule"): G-0019 = mean per-sequence IDSW difference ≤ 0; the pin also
  needs the t-interval lower bound > −1 and leave-one-out bootstrap lower
  bounds > −1 on dev. The gate G-0018 stays the bootstrap bound alone.
- Budget (OC-089): the GPU work is the detector caches only, each a full
  second pass, about 55,500 frames per pass. At the measured DanceTrack
  rates of about 45 ms (R50) and 12 ms (light) per frame, that is about
  1 h 50 min of GPU for train and val together, well inside 10 GPU-hours.
  Tracker runs are CPU. Nothing is cut.
- Ambiguity rule details (OC-090): all decisions at frame t use one state,
  the boxes after the LK step and before any snap at t. "Tracks" means all
  tracks, misses > 0 included (as OC-086). "Light boxes" means those with
  score ≥ light_score. The pairs are D9's Hungarian pairs with IoU ≥
  snap_iou; a pair is vetoed if the overlap condition fails, and there is
  no extra greedy check. The veto share is vetoed pairs / Hungarian pairs.
- Val protocol (OC-091): before the pin, val is only checked for the files
  and seqinfo.ini (45 sequences, frame counts against img1); gt.txt is not
  opened. After the pin, TrackEval reads val GT once in the gate run. A
  run that crashes or is cut short produces no value and is re-run whole
  (long-job). Once a value is computed, nothing is re-run.
- SportsMOT GT and classes (OC-092): the gt.txt files are read by TrackEval
  MotChallenge2DBox as for DanceTrack, with the same class handling. The
  first smoke test checks that TrackEval parses the comma-space format,
  with a hand-made tracker file equal to GT giving HOTA 100. Detections of
  people who are not annotated (e.g. referees) count the same against both
  arms. No extra filtering.
