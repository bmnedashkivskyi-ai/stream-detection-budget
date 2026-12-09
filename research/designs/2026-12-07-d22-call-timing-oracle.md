# Design Note: D22: segment-DP call-timing oracle vs fixed stride (LK, train1 dev)

Date: 2026-12-07 · Status: approved (owner, 2026-12-07)
Goal: research/goal-16-call-timing-oracle.md

## Hypothesis
On the 20 DanceTrack train1 sequences, with the LK carrier and the
existing Faster R-CNN cache, a call schedule chosen with ground truth (a
segment DP that minimises the carried-box error) at 1 in 12 scores a mean
per-sequence HOTA at least 1.0 point above the 12-phase mean of fixed
stride 12, with the lower bound of the paired bootstrap 95% CI ≥ +1.0
(the owner's reopen bar). The opposite outcome (CI upper bound < +1.0)
closes the call-timing line for this oracle, carrier, detector and data.

## Approaches (owner chose 1)
1. **Segment DP on the carried-box error (chosen).** Optimal for the
   total box error of the real tracker (see Grounding: the error between
   calls depends only on the last call frame); ignores identities.
2. Greedy on real tracker runs: call where the current carried error is
   largest, re-run, repeat. Sees identity state, but myopic and about
   100–150 tracker runs per sequence and budget.
3. Local search on HOTA after the DP: tighter, but best-of-many on HOTA
   itself and hours of CPU.

## Grounding: what was actually read or run
- `sdb/track.py` `run_sequence`, carrier "lk" (lines ~954–1000 at
  6fd35ad): on frames t ≥ 2 every track's box moves by
  `flow_box(prev, cur, box)`, which depends only on that box and the two
  frames. At a call, detections with score ≥ `DET_SCORE` (0.5) are
  Hungarian-matched to all tracks; a matched track takes the detection
  box and `misses = 0`; unmatched tracks get `misses += 1`; every
  unmatched detection is born with `misses = 0`. Only tracks with
  `misses == 0` are reported. **So on every frame t, the reported boxes
  are exactly the detections (score ≥ 0.5) of the last call frame
  a ≤ t, each moved by `flow_box` from a to t, whatever the earlier
  history.** Identities, and the unreported tracks that can be matched
  again, do depend on history. Hence the per-frame box error under any
  schedule is e(a(t), t), with a(t) the last call frame, and a table
  e(a, t) gives the total box error of every schedule exactly.
- `sdb/policy.py` `box_error(gt, rep)`: 1 − mean over GT boxes of the
  best IoU with any reported box; 0 without GT; 1 with GT and no boxes
  (the D6 label). `load_gt` reads `gt.txt` (MOT x, y, w, h) and
  returns x1, y1, x2, y2.
- `sdb/run_schedules.py`: schedules `every`, `stride4/8/12/16` (all
  phases), `trigger`; TrackEval per (schedule, phase); duplicate-run
  scripts in `scripts/` compare A and B with `cmp` and `diff -r`.
- Data: 20 train1 sequences, 21,719 frames (403 to 2,163 per
  sequence); cache `runs/dets/train1/*.npz` (sha256 in
  data_manifest/README.md), mean 10.6 detections with score ≥ 0.5 per
  frame (5.2 to 33.8 per sequence; computed 2026-12-07).
- LK fixed-stride rows exist for all 20 sequences in
  `results/d8_dev_base.csv` (stride 8 and 12), made with code @ an
  older commit; not reused (see Plan of runs).

## Oracle (fixed before any run)
Per sequence (n frames) and budget k ∈ {8, 12, 16}:
- Call count cap N_k = 1 + floor((n − 1)/k), the call count of stride-k
  phase 0. Every other phase has N_k or N_k + 1 calls, so the oracle
  never has more calls than any phase. The oracle uses **at most**
  N_k calls (my call: a call can raise the error; the DP may skip it).
- Frame 1 is always a call. Maximum gap G_k = 4k frames: every gap
  between consecutive calls, and from the last call to frame n + 1, is
  ≤ G_k. One table with G = 64 serves all three budgets.
- Table: for each a in 1..n, start from the detections of frame a with
  score ≥ 0.5, move each with `flow_box` on the same grey frames the
  tracker uses (`load_gray`, `FLOW_SCALE`), and record
  e(a, t) = box_error(GT_t, boxes) for t = a..min(n, a + G − 1).
- DP: choose 1 = c_1 < … < c_m (m ≤ N_k), gaps ≤ G_k, minimising
  Σ_t e(a(t), t). Ties broken toward the earlier call frame, so the
  output is deterministic.
- The real tracker (`run_sequence`, carrier "lk", unchanged) then runs
  with the schedule "call on c_1..c_m" and TrackEval scores it, as every
  other arm.

## Validity checks (hard assertions, not gates)
1. For every sequence, the table reproduces the real tracker exactly:
   for stride 12 phase 0 and for the oracle schedule at 1 in 12, the
   per-frame box_error of the tracker's reported boxes (the rows that
   `run_sequence` returns, in memory, before `write_mot` rounds them to
   0.01 px) equals e(a(t), t) from the table, to 1e-6.
2. Oracle total error ≤ total error of stride-k phase 0 (same call
   count N_k), for each sequence and k.
3. Oracle calls ≤ N_k; frame 1 called; gaps ≤ G_k.
4. Table, schedules, tracker files and CSVs from passes A and B are
   byte-identical (A == B, owner Ruling 2026-11-05); ≤ 4 workers.

## Plan of runs
- Fixed-stride arms on the 20 sequences with the current code: LK
  stride 8, 12 and 16, all phases (720 tracker runs), A and B.
- Oracle table and DP, A and B; oracle arms at 1 in 8, 12, 16 (60
  tracker runs), A and B.
- Smoke run first on one sequence (dancetrack0027, 403 frames): peak
  memory (`/usr/bin/time -v`), wall time, and checks 1–3, under
  long-job.
- Speed (my call, OC-166): only speed-ups that leave every output byte
  identical are allowed (grey frames held in memory per sequence, one
  table per sequence shared by the three budgets, sequences in parallel
  up to 4 workers). If the smoke run projects more than 6 h of wall time
  for both passes of table, DP and tracker runs, nothing more runs until
  the owner rules; G, the sequences and the error are never changed to
  save time.

## Iteration budget
None. The oracle's settings above are fixed before its first run; a
change found necessary because of a defect is an implementation fix
recorded in the Ledger, not an attempt. Data: the 20 train1 sequences
(dev; disjoint from every gate split: DanceTrack val, train2, SportsMOT
val, MOT17 train).

## Proposed Gates
None. The oracle reads dev GT and is exploratory by construction. The
decision is the owner's rule (Ledger 2026-12-07 · Ruling · Goal 16
decision rule), evaluated on `results/d22_oracle_dev.csv` and
`results/d22_stride_dev.csv` with a paired bootstrap, 10,000 resamples
over sequences, seed 20261207.

## Reported (exploratory)
Table: budget × {fixed stride all-phase mean, best phase per sequence,
oracle} HOTA, and per budget the mean gain oracle − stride with its
paired bootstrap 95% CI; DetA, AssA, IDSW and calls next to it; total
box error per arm. Best phase per sequence is a trivial oracle (phase
chosen with GT), reported for scale.

## Named risk
The DP minimises box error and ignores identities: it may bunch calls
where boxes are hard and leave long gaps elsewhere (up to 4k), which can
raise identity switches, so the HOTA gain is smaller than the box-error
gain, or negative. Seen as oracle AssA or IDSW worse than the stride
while DetA rises. A second risk: the gain sits near +1.0 with a wide CI
over 20 sequences, giving the inconclusive outcome.

## Timing and cost numbers
None reported as results. CPU wall time goes to research/process-log.md.

## Scope of claim
A reopen says: at 1 in 12, with this detector and the LK carrier, on
these 20 dev sequences, a GT-informed schedule found at least one HOTA
point of room over a fixed stride. It does not say a schedule without
GT can reach it. A close says: this box-error oracle found less than
one point of room; a HOTA- or identity-aware oracle could find more.
Nothing transfers to other carriers (D10), detectors or data without a
new run.

## Non-goals
A learned or hand-designed call policy (owner: oracle bound only); val
or any gate split; other carriers; detector time.
