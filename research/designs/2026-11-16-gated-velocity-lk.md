# Design Note: LK with a confidence-gated detector-box velocity at fixed stride 12 on SportsMOT

Date: 2026-11-16 · Status: approved by the owner after one builder-check round (no questions; design calls OC-104..OC-106)
Goal: research/goal-08-lk-motion-correction.md (direction 1 of K = 2, "D12")

## Designed around
Goal 08 asks whether LK with a motion correction built from the expensive
detector's own boxes (no second detector) at stride 12 is not worse than LK
at stride 8 (Ruling 2026-11-14 "Goal 08: LK with motion correction at
stride 12 vs LK stride 8 on SportsMOT, three gates"). The owner's picture of
the failure is a player's own sudden burst, not camera panning (conversation
2026-11-16), and any correction built from detector boxes is admissible
(owner, same conversation).

A per-track gain on LK's displacement was proposed first and dropped before
any code: the grounding below shows that LK's under-following is not a stable
property of a person (owner accepted the replacement, conversation 2026-11-16).

## Hypothesis
On SportsMOT val, with the R50 detector at a fixed stride of 12 (all 12
phases), the LK tracker of `sdb/track.py` changed only in this way: on a
non-call frame, a track whose LK step kept fewer than a share `vel_conf` of
its grid points moves its centre by a blend of the LK displacement and the
track's velocity from its last two matched detector boxes (weight
`vel_weight` on the velocity) gives, against the LK tracker at a fixed
stride of 8 (8-phase mean):
1. per-sequence HOTA (12-phase mean) whose paired difference has a 95%
   bootstrap CI lower bound above −1;
2. no more identity switches per sequence on average;
3. MOTA not lower on average.

## Grounding: what was actually read or run
- `sdb/track.py`: `flow_box` (8 × 8 grid inside 0.8 of the box, forward-
  backward check, median displacement, median scale clipped to
  [0.8, 1.25], confidence = share of kept points; fewer than 4 points: the
  box is not moved); `run_sequence` (LK step on every frame t ≥ 2 for every
  track, misses included; at a call, Hungarian IoU ≥ 0.3, a matched track
  takes the detection box; births; removal after 2 missed calls).
- Goal 08 grounding oracle (exploratory dev, SportsMOT train, 45
  sequences; scripts/goal08_ceiling.sh, A == B; output
  research/diagnostics/goal08_ceiling_summary_dev.txt): the oracle that
  moves each box by its GT person's centre motion, size kept, at stride 12
  gives an exploratory +4.36 HOTA over LK stride 8 (CI lower an
  exploratory +3.87), mean MOTA difference an exploratory +2.61 (lower on
  4/45 sequences), mean IDSW difference an exploratory −40.66. LK at
  stride 12: HOTA an exploratory −1.42 (CI lower −1.60), MOTA −5.78 (lower
  on 45/45), IDSW +2.60.
- LK under-following on SportsMOT train (exploratory dev;
  research/diagnostics/d12_lk_gain_consistency.py, output
  research/diagnostics/d12_lk_gain_consistency_output.txt; the existing LK
  step carries GT boxes over consecutive 12-frame intervals, no detector, no
  association, no D12 code; intervals where the GT centre moved ≥ 0.15 of
  the box side, n = 22,581):
  - projection gain (1 = follows GT): quantiles 10/25/50/75/90 an
    exploratory 0.427 / 0.793 / 0.962 / 1.034 / 1.163. LK follows most
    intervals; the loss sits in a tail.
  - per-person stability: ICC(1) over 634 ids an exploratory 0.058;
    Spearman correlation of a person's consecutive intervals an exploratory
    0.269. Under-following is episodic, not a property of the person, so a
    per-track gain was dropped.
  - by the lowest LK confidence over the interval: confidence ≥ 0.9
    (an exploratory 47.7% of intervals) has gain < 0.5 in 3.2%;
    0.75–0.9 (25.2%) in 11.6%; 0.5–0.75 (19.1%) in 24.9%; below 0.5
    (8.0%) in about 32%. Low LK confidence flags the lagging intervals,
    with many false alarms.
- Not measured: how well a detector-box velocity predicts the GT motion on
  the low-confidence intervals (that would be a run of this direction's
  intervention; it is attempt 01).
- SportsMOT val: used once (G-0018, G-0019, D10). The LK stride-8 val arm
  is results/d10_val_lk.csv. D11's gates G-0020..G-0022 were never
  evaluated.

## The carrier — my calls (decisions-log OC-104..OC-108)
New carrier `"lkv"` in `run_sequence`, with `carrier_cfg` keys `vel_conf`
(0 < x ≤ 1) and `vel_weight` (0 < x ≤ 1), both required, unknown keys
rejected; the config file and its sha256 are recorded with each run as for
the D8/D10 configs.
- Velocity: each track stores the centre and frame of its last two matched
  detector boxes (a birth counts as a matched box at its frame). With two
  stored, v = (c_last − c_prev) / (f_last − f_prev) in full-resolution px
  per frame; with fewer, the track has no velocity. A missed call does not
  clear the stored boxes.
  The two boxes must be at least 12 frames apart, else no velocity (OC-107,
  added after the final code review, before any run: in phases 1–11 the
  first interval after frame 1 is shorter than 12).
- Step on a frame t ≥ 2 (call frames too, as the LK step runs before the
  call's association; misses included): run `flow_box` as now, giving the
  LK box, its displacement d_LK (zero when fewer than 4 points survived)
  and confidence c. If c < vel_conf and the track has a velocity: the new
  centre is the old centre + vel_weight · v + (1 − vel_weight) · d_LK,
  the new width and height those of the LK box; else the LK box. The
  track's confidence stays c.
- Everything else as LK: detector calls, Hungarian matching, births,
  removal. With carrier "lk" the output stays byte-identical
  (golden-hash test on the existing LK base).
- Attempt 01: vel_conf 0.75, vel_weight 0.5 (my call: the middle of the
  confidence table above; half weight because the velocity is a 12-frame
  average and misses a fresh burst).
- Iteration within N = 10 changes one of vel_conf or vel_weight per
  attempt, guided by the iteration log (share of steps gated, per-sequence
  differences). A change to the velocity rule itself is a new direction,
  not an attempt.

## Data
- Dev: the 45 SportsMOT train sequences, all 12 phases of stride 12, A/B.
  Base: results/d10_dev_base.csv (LK stride 8 and 12).
- Gate: SportsMOT val, 45 sequences, second use.
- The LK stride-8 val arm is the existing results/d10_val_lk.csv (LK's code
  path unchanged since; golden-hash test). The candidate is run A/B.

## Iteration budget and pin rule (owner, conversation 2026-11-16: "так" to N = 10 and D11's pin rule)
- N = 10 attempts on dev; attempt 01 counts.
- A dev attempt is pinned when, against LK stride 8 on dev with seed
  20261113: the bootstrap, t and every leave-one-out lower bound of the
  HOTA difference are > −1; the mean IDSW difference is ≤ 0; and the mean
  MOTA difference is ≥ +1 (`gate_stats proxy-d11`, reused unchanged on
  the D12 attempt CSV).
- The first attempt meeting it is pinned by a Ledger Ruling naming the
  gates and goes to val unchanged. N spent without a pin:
  `Direction-closed` negative.

## Proposed gates (on SportsMOT val; each per-sequence value is a 12-phase candidate mean minus an 8-phase LK stride-8 mean)
- G-0023 (HOTA): lower bound of the 95% paired bootstrap CI, seed
  20261113, 10,000 resamples, > −1.
- G-0024 (identity): mean IDSW difference ≤ 0.
- G-0025 (MOTA): mean MOTA difference ≥ 0.
- Each value is ±1e9 (failing) unless the candidate file has exactly 12
  stride12 rows and the LK file exactly 8 stride8 rows for the same 45
  sequences. Bars from the Goal 08 Ruling 2026-11-14; DetA reported, not
  gated.

## Scope of claim
A pass of all three licenses: "on SportsMOT val, with this expensive
detector at a fixed stride of 12 and the LK tracker whose centre step is
blended with a velocity from the track's last two detector boxes when LK
keeps few points, HOTA is not worse than LK stride 8 by more than 1 point
(95% CI lower bound), with no more identity switches and no lower MOTA on
average; DetA is reported, not gated".

It does not license claims about bursts as such (no burst is identified),
about other motion priors, other detectors, other datasets, or net compute
beyond "no second detector; the carrier adds per-track arithmetic to LK".

## Non-goals
- Changing the detector, its schedule, call-time association, births or
  removal.
- A second detector or any learned component.
- Camera-motion compensation.

## Named risk
The velocity is a 12-frame average from detector boxes; a player who bursts
from standing has no useful velocity, and that is the owner's picture of the
failure. If the low-confidence steps are mostly such bursts, the blend moves
boxes the wrong amount and HOTA/MOTA stay at LK stride 12's level or fall.
We would see it as attempts whose gated-step share is high while MOTA does
not move from LK stride 12 (−5.78 on dev).

## Other risks
- Many gated steps are false alarms (LK was right); blending in an average
  velocity there may move good boxes off their person, raising IDSW.
- The dev MOTA margin (+1) may close D12 on dev although an attempt at +0
  to +1 could pass on val.
- Host instability (process-log 2026-11-16): runs pinned off WSL vCPU 7
  (OC-103), duplicate runs as before.
