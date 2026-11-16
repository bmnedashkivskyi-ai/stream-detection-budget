# Design Note: LK with background-motion masking at fixed stride 12 on SportsMOT

Date: 2026-11-16 · Status: approved by the owner after one builder-check round (Goal reading OC-109, N = 10 and D11 pin rule confirmed; pre-flight OC-110, scripts OC-111)
Goal: research/goal-08-lk-motion-correction.md (direction 2 of K = 2, "D13")

## Designed around
D12 (direction 1) closed negative on the dev pin rule after 1 of 10
attempts (Ledger 2026-11-16 "D12 (Goal 08, direction 1): negative on the dev
pin rule"; research/designs/2026-11-16-gated-velocity-lk.outcome.md):
blending a 12-frame detector-box velocity into the LK step on low-confidence
steps made the carrier slightly worse than plain LK at stride 12 on HOTA,
MOTA and IDSW (exploratory dev). Low LK confidence flagged lagging intervals
with many false alarms, and an average velocity cannot follow a change of
motion. D13 therefore (a) leaves the LK step unchanged wherever its points
agree with each other, (b) uses no velocity, and (c) corrects only the
specific failure measured below: LK's median taken over background points.

The owner asked for the design to be made without questions ("починай",
conversation 2026-11-16) and approves the written note.

## Hypothesis
On SportsMOT val, with the R50 detector at a fixed stride of 12 (all 12
phases), the LK tracker of `sdb/track.py` changed only in this way: on each
frame, the background motion is the median LK displacement of a frame grid
outside all track boxes; in each track's LK step, grid points whose
displacement is within `bg_tol` of the background motion are dropped when
at least a share `fg_min` of the kept points remain, and the box moves by
the median of the remaining points; gives, against the LK tracker at a fixed
stride of 8 (8-phase mean):
1. per-sequence HOTA (12-phase mean) whose paired difference has a 95%
   bootstrap CI lower bound above −1;
2. no more identity switches per sequence on average;
3. MOTA not lower on average.

## Reading of the Goal (my call, OC-109)
Goal 08 asks for "a motion correction built from the expensive detector's
own boxes (no second detector)". D13's correction uses the track boxes, which
come from the expensive detector's boxes, to separate person from background
(the background is the frame outside them); it adds no detector and no
learned model. It also uses image motion outside the boxes, which D12 did
not. If the owner reads the Goal as "only box coordinates may enter the
correction", D13 is outside it and is not opened.

## Grounding: what was actually read or run
- `sdb/track.py` `flow_box` (8 × 8 grid inside 0.8 of the box, forward-
  backward check FB_MAX 1.0 px at scale 0.5, median displacement, median
  scale, MIN_POINTS 4) and `run_sequence` (LK step on every frame t ≥ 2 for
  every track, misses included).
- MOTA decomposition of the existing LK base on dev (research/diagnostics/goal08_mota_decomp.py,
  output research/diagnostics/goal08_mota_decomp_output.txt; tracker files
  of the run behind results/d10_dev_base.csv re-evaluated with TrackEval
  CLEAR, per-sequence MOTA and IDSW checked equal to that CSV): LK stride 12
  − LK stride 8, summed over the 45 sequences of per-sequence phase means:
  FN an exploratory +8,988.9 (an exploratory −2.876 MOTA points), FP an
  exploratory +9,050.5 (an exploratory −2.895), IDSW an exploratory +116.8
  (an exploratory −0.037). FN and FP rise by the same amount and IDSW
  hardly moves: the MOTA loss of stride 12 is boxes that drift below IoU 0.5
  of their person, not identity.
- Background pull of the existing LK step on dev (research/diagnostics/goal08_lk_background_pull.py,
  output research/diagnostics/goal08_lk_background_pull_output.txt; GT boxes
  carried 12 frames by `flow_box` over consecutive intervals, intervals where
  the GT centre moved ≥ 0.15 of the box side, n = 22,581; background = median
  forward-backward-checked LK displacement of a 24 × 14 frame grid outside
  every GT box, summed over the interval):
  - intervals where LK's projection gain on the GT centre motion is ≥ 0.8
    (n = 16,809): the LK motion is closer to the background motion than to
    the GT motion in an exploratory 9.0%; the median projection of the
    background motion on the GT motion is an exploratory 0.999 (the camera
    follows these people);
  - intervals with projection gain < 0.5 (n = 2,663): the LK motion is
    closer to the background motion in an exploratory 67.9%; the median
    projection of the background motion on the GT motion is an exploratory
    −0.158 (the person moves differently from the background).
- D12 grounding on the same intervals (research/diagnostics/d12_lk_gain_consistency_output.txt):
  median projection gain an exploratory 0.962; gain < 0.5 in an exploratory
  11.8% of moved intervals (2,663 of 22,581).
- Not measured: how the masked median would move these boxes (that is a run
  of this direction's intervention; it is attempt 01); background estimated
  outside track boxes instead of GT boxes.
- SportsMOT val: used once (G-0018, G-0019). D11's and D12's gates were
  never evaluated.

## The carrier — my calls (decisions-log OC-109..OC-111)
New carrier `"lkb"` in `run_sequence`, config keys exactly `carrier`
("lkb"), `bg_tol` (> 0, px at flow scale per frame) and `fg_min`
(0 < x ≤ 1); config file and sha256 recorded as for lkv.
- Background motion, once per frame t ≥ 2: LK (same LK_PARAMS, same
  forward-backward check FB_MAX) on a 24 × 14 grid over the frame at flow
  scale (3%–97% of width and height), keeping points outside every track
  box (all tracks, misses included, boxes before this frame's step); the
  median displacement of the kept points is bg. Fewer than 8 kept points:
  no bg on this frame (all tracks take the plain LK step).
- Track step: the LK grid and forward-backward check as `flow_box`; among
  the kept points, fg = points whose displacement differs from bg by more
  than bg_tol (Euclidean, flow scale). If len(fg) ≥ max(MIN_POINTS,
  fg_min · len(kept)): the centre moves by the median displacement of fg and
  the scale is estimated from fg as `flow_box` does; else the plain LK
  step. Confidence stays the share of kept points of the whole grid.
- Everything else as LK: detector calls, matching, births, removal; carrier
  "lk" output byte-identical (golden test).
- Attempt 01: bg_tol 1.0, fg_min 0.25 (my call: 1 px at half resolution is
  the forward-backward tolerance; a quarter of the kept points is about the
  share of an 8 × 8 grid inside 0.8 of a player box that lands on the
  player; neither is fit to data).
- Pre-flight (OC-110): the implementation smoke reads only the lkb
  counters on 3 train sequences, phase 0, no evaluation; not an attempt. If
  the masked share of track steps is below 0.05, bg_tol is halved once before
  attempt 01.
- Iteration within N changes one of bg_tol or fg_min per attempt. A change
  of the rule (grid, how bg is estimated, what replaces the median) is a new
  direction. Counted per job: track steps, steps with bg, masked steps.

## Data
- Dev: the 45 SportsMOT train sequences, all 12 phases of stride 12, A/B.
  Base: results/d10_dev_base.csv (LK stride 8 and 12).
- Gate: SportsMOT val, 45 sequences, second use.
- The LK stride-8 val arm is the existing results/d10_val_lk.csv (LK's path
  unchanged; golden test). Candidate run A/B, bound to the pinned code
  (as OC-108).

## Iteration budget and pin rule
- Owner (conversation 2026-11-16, "так"): as D12, N = 10 dev
  attempts and D11's pin rule (bootstrap, t and every leave-one-out lower
  bound of the HOTA difference > −1; mean IDSW difference ≤ 0; mean MOTA
  difference ≥ +1; seed 20261113; `gate_stats proxy-d11`).
- Calendar: Goal 08 runs to 2026-11-21; an attempt takes about 3.5 h of
  wall time for A and B (D12), so about 10 attempts fit only if run back to
  back.
- First attempt meeting the pin rule: a pin Ruling naming the gates,
  quoting the config sha256 and the attempt's git commit, then val
  unchanged. N spent: `Direction-closed` negative, then at K = 2 a
  `Concept-review` for Goal 08.

## Proposed gates (on SportsMOT val; per-sequence 12-phase candidate mean − 8-phase LK stride-8 mean)
- G-0026 (HOTA): lower bound of the 95% paired bootstrap CI, seed
  20261113, 10,000 resamples, > −1.
- G-0027 (identity): mean IDSW difference ≤ 0.
- G-0028 (MOTA): mean MOTA difference ≥ 0.
- ∓1e9 unless the candidate file (results/d13_val_gate.csv) has exactly 12
  stride12 rows and results/d10_val_lk.csv exactly 8 stride8 rows for the
  same 45 sequences. Bars from the Goal 08 Ruling 2026-11-14; DetA
  reported, not gated.

## Scope of claim
A pass of all three licenses: "on SportsMOT val, with this expensive
detector at a fixed stride of 12 and the LK tracker whose step drops grid
points that move like the background outside the track boxes, HOTA is not
worse than LK stride 8 by more than 1 point (95% CI lower bound), with no
more identity switches and no lower MOTA on average; DetA is reported, not
gated". It does not license claims about camera-motion compensation in
general, other masking rules, other detectors, datasets or net compute
beyond "one extra LK pass on a 336-point frame grid per frame".

## Non-goals
- Changing the detector, its schedule, call-time association, births or
  removal; a second detector; any learned component; a velocity prior.

## Named risk
When the camera follows a person exactly, that person's points move like the
background and would be dropped. The fg_min floor keeps the plain LK step
there, but a person moving slightly against a following camera could be
carried by a few noisy points. We would see it as attempts where the masked
share is high and HOTA or IDSW are worse than LK stride 12.

## Other risks
- In crowds the non-background points inside a box may belong to another
  person crossing it; the box then follows the wrong person (IDSW up).
- Tracks of unannotated people (the detector's FP boxes are an exploratory
  three times the GT boxes on dev) count as foreground in the background
  mask; a frame full of track boxes leaves few background points (the
  8-point floor falls back to LK).
- The dev MOTA margin (+1) needs about 6.8 MOTA points over LK stride 12
  (exploratory); the GT-centre oracle gives about 8.4 (exploratory), so the
  correction must recover most of the oracle's gain.
- Host instability: runs pinned off WSL vCPU 7 (OC-103), duplicate runs.
