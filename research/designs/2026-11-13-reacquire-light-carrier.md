# Design Note: re-acquiring light-detector carrier at fixed stride 12 on SportsMOT

Date: 2026-11-13 · Status: approved under delegation after one builder-check round (6 questions, all settled as orchestrator calls OC-095..OC-100)
Goal: research/goal-07-robust-light-carrier.md (direction 2 of K = 2, "D11")

## Designed around
D10 (direction 1) passed G-0018 and G-0019 on SportsMOT val, but MOTA was
worse than LK stride 8 by 3.26 and DetA by 0.30
(research/designs/2026-11-10-gated-light-carrier.outcome.md). The owner
asked for a direction that does not make MOTA worse.

The selection analysis on dev (research/designs/2026-11-12-goal07-direction2-selection.md,
exploratory) found two things:
- D10's losses are boxes that slide off their own person between
  expensive-detector calls.
- Two classes of events dominate:
  - H2: the own person's light box exists, but the track does not reach it
    at IoU 0.5 (an exploratory 38.2% of events);
  - H4: the track is snapped onto a light box that is not its person's box
    (an exploratory 29.4%).

Its nearest oracle, O4, is an exploratory bound of +4.80 MOTA over LK
stride 8. No snap oracle reaches LK stride 8 on DetA, so DetA is reported
without a bar (Ruling 2026-11-13 "Goal 07 direction 2: re-acquisition with
a consistency check; DetA reported without a bar").

## Hypothesis
The setup on SportsMOT val:
- R50 at a fixed stride of 12;
- the D10 light carrier (same light detector, same veto);
- two changes between calls:
  - (a) a consistency check that rejects a snap when the light box's size
    or shape disagrees with the track's LK-moved box;
  - (b) a re-acquisition step that snaps a track D10 left unsnapped to a
    light box found with a wider gate, when that pairing is unambiguous and
    consistent.

This gives, against the LK tracker at a fixed stride of 8 (8-phase mean):
1. per-sequence HOTA (12-phase mean) whose paired difference has a 95%
   bootstrap CI lower bound above −1;
2. no more identity switches per sequence on average;
3. MOTA not lower on average.

## Grounding: what was actually read or run
- `sdb/track.py`:
  - `snap_boxes` (Hungarian pairs at snap_iou, amb_iou veto, `detail`
    lists);
  - `run_sequence(carrier="light")`, including `snap_hook` (a diagnostics
    hook; D11 does not use it).
- `sdb/run_schedules.py --resume`; `sdb/gate_stats.py` (`proxy-d10`,
  `G-0018`, `G-0019`).
- Runs on the existing system, all on dev, read:
  - research/diagnostics/d10_error_decomp_output.txt;
  - research/diagnostics/goal07_dir2_events_A_output.txt;
  - research/diagnostics/goal07_dir2_oracles_A_output.txt.
- SportsMOT val was used once, for G-0018 and G-0019. Its LK stride-8
  results (results/d10_val_lk.csv) and D10's val metrics are known.
- Not run: any D11 carrier.

## The carrier — my calls
New optional keys in the light config. Absent keys give D10 behaviour,
byte-identical.
- `consist_scale` (> 1): a snap from D10's step is kept only if the light
  box's area ratio to the track's pre-snap box is within
  [1/consist_scale², consist_scale²], and its aspect ratio (w/h) ratio is
  within [1/consist_scale, consist_scale]. Otherwise the track keeps its
  LK box.
  - Attempt 01: 1.3.
  - Aimed at H4.
- `reacq_iou` (0 < x < snap_iou): after D10's step, a track with no snap at
  this frame has candidates. A candidate is a light box with score ≥
  light_score, not snapped to any track at this frame, with IoU(track,
  box) ≥ reacq_iou, that passes the consistency check.
  - The track is snapped only if it has exactly one candidate and that box
    is a candidate of no other track.
  - Attempt 01: 0.1.
  - Aimed at H2.
- Unchanged from D10: light_score 0.5, snap_iou 0.5, amb_iou 0.3, replace.
- Order and pools (OC-095..OC-098): per non-call frame t ≥ 2,
  D10 Hungarian + veto, then the consistency check on D10's snaps, then
  re-acquisition. A track whose snap the check rejects keeps its LK box
  and does not re-acquire at that frame. Only tracks with no Hungarian
  pair at snap_iou may re-acquire. Candidate boxes exclude every box
  Hungarian-paired at that frame (snapped, vetoed or rejected). A
  candidate box must have IoU ≥ reacq_iou with no other track at all.
  A re-acquired snap replaces the box as a D10 snap does.
- Code: the hook branch and the plain branch of the light snap step in
  `run_sequence` are merged into one path first (final review of the
  selection branch, Important 1, deferred to D11). D10 output stays
  byte-identical (golden-hash test).
- Iteration within N = 10 changes one of consist_scale, reacq_iou or
  light_score per attempt, guided by the iteration log's event classes.
  The logging hook of the selection analysis may be used on dev attempts.

## Data
- Dev: the 45 SportsMOT train sequences, all 12 phases of stride 12.
- Base: results/d10_dev_base.csv (LK stride 8 and 12). D10 reference:
  results/d10_dev_attempt01.csv.
- Gate: SportsMOT val, 45 sequences, second use.
- The LK stride-8 arm on val is the existing results/d10_val_lk.csv (my
  call). LK's code path is unchanged since that run; its A == B was shown
  on 2026-11-12. The candidate is run by its own script, A/B.

## Pin rule (owner Ruling 2026-11-13 "Goal 07 direction 2 (D11): pin rule with a MOTA margin")
A dev attempt is pinned when all of the following hold:
- `gate_stats proxy-d10` would print pin_ok True, against
  results/d10_dev_base.csv;
- the mean per-sequence MOTA difference (12-phase mean − LK stride-8
  8-phase mean) is ≥ +1.

This is implemented as a new mode `proxy-d11` with seed 20261113 (OC-099):
the five statistics, then `pin_ok`. Attempt 01 counts within N (OC-100). The first attempt meeting it is pinned by a Ledger Ruling naming
the gates, and goes to val unchanged. If N runs out: `Direction-closed`
negative.

## Proposed gates (on SportsMOT val; each per-sequence value is a 12-phase candidate mean minus an 8-phase LK stride-8 mean)
- G-0020 (HOTA): lower bound of the 95% paired bootstrap CI, seed
  20261113, 10,000 resamples, > −1.
- G-0021 (identity): mean IDSW difference ≤ 0.
- G-0022 (MOTA): mean MOTA difference ≥ 0.
- Each value is ±1e9 (failing) unless the candidate file has exactly 12
  stride12 rows and the LK file exactly 8 stride8 rows for the same 45
  sequences.

## Scope of claim
A pass of all three licenses: "on SportsMOT val, with this expensive
detector at a fixed stride of 12 and a MobileNetV3-Large-FPN light detector
that only moves existing tracks, with re-acquisition and a consistency
check, HOTA is not worse than LK stride 8 by more than 1 point (95% CI
lower bound), with no more identity switches and no lower MOTA on average;
DetA is reported, not gated".

It does not license claims about DetA parity, net compute, other light
detectors or other datasets.

## Non-goals
- Changing the expensive detector, births, removal or call-time
  association.
- Changing the light detector or training anything.

## Risks
- Re-acquisition with a wide gate may snap onto a neighbour in crowds,
  raising IDSW. The uniqueness rule and the consistency check are the
  guard; the dev identity condition catches it.
- Consistency filtering removes snaps and may lower DetA further.
- The dev MOTA margin (+1) may close D11 on dev.
