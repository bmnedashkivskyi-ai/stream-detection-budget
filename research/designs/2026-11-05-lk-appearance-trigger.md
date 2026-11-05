# Design Note: Budgeted trigger on appearance consistency, LK carrier, 1 in 16 calls

Date: 2026-11-05 · Status: approved under delegation after one builder-check round ("nothing important left") (owner Ruling 2026-11-05 "Owner delegates closable design calls to the orchestrator"; orchestrator calls are marked "my call" and listed in research/decisions-log.md)
Goal: research/goal-02-kalman-appearance-trigger.md, as amended by the Ledger Ruling 2026-11-05 "Goal 02 carrier changed: LK flow carries boxes, the confidence is appearance consistency". This is Goal 02's last direction (Ruling "D2 counts toward K = 2 of Goal 02; the next direction is the last").

## Hypothesis
On DanceTrack val, with the torchvision Faster R-CNN R50-FPN v2 detector
(COCO person) and the LK tracker of `sdb/track.py` (unchanged), a detector
schedule triggered by each track's appearance consistency (cosine
similarity of an ImageNet ResNet-18 embedding of its current box to the
embedding of its detection box at its last match), held to at most the
call count of a fixed stride 16, gives a mean per-sequence HOTA at least
5% (relative) above the 16-phase-mean stride 16, with a paired bootstrap
95% CI of the difference above 0, and within 5 HOTA points of detecting
every frame.

## Grounding: what was actually read or run
- Code: `sdb/track.py` (LK tracker, `run_sequence`, `FrameState`,
  report rule `misses == 0`), `sdb/trigger.py` (`BudgetedTrigger`,
  `parse_trigger_config`, `split_trigger_params`), `sdb/appearance.py`
  (`Embedder`, `AppUncSignal`: crop, ResNet-18, reference from the
  detection box, timing), `sdb/run_schedules.py`, `scripts/ab_check.sh`,
  commit 07d2d8b.
- LK dev baselines exist and apply unchanged (same tracker, same
  detections): `results/d1_dev_base.csv` (every + 16-phase stride 16,
  duplicate-run checked in D1). Means of per-sequence HOTA: an exploratory
  30.84 every frame and an exploratory 24.36 stride 16 (Ledger claim-audit
  of the D2 Design Note reproduced them). So E ≥ 1.05·S holds on dev and
  the D2 stop check OC-010 would pass.
- D1 (LK carrier, point-survival signal): three attempts missed the dev
  proxy; at best an exploratory −6.66 against every frame and an
  exploratory −0.0078 relative to stride 16 (D1 outcome note, claim audit
  clear).
- Embedding: GPU ResNet-18 embeddings were byte-identical across two
  processes on dev crops (D2 iteration log, Step 1); on the D2 smoke run an
  exploratory 10–16 ms per frame of crop + embedding (not a recorded
  result; to be measured and reported here).
- Not run: this signal on the LK tracker, in any form.

## The tracker — my call, OC-017
`sdb/track.py` LK tracker with its D1 constants, unchanged. One optional
argument is added to `run_sequence`: `signal=None`. With a signal, after
the flow step and before the schedule decides, `signal.on_frame(t, path,
reported_tracks)` returns one confidence per reported track and replaces
`FrameState.track_confs`; after a detector call, `signal.on_match(t,
path, pairs)` receives (track, detection box) for every matched and every
new track. Without a signal, output is byte-identical to the current code
(a test against the committed golden file and a stride run). The signal
never changes boxes, IDs or association.

## The confidence signal — my calls, OC-018
- `AppSignal(embedder, timing)`: the D2 `AppUncSignal` with `conf = app`
  (no uncertainty factor), `app = cos(e_now, e_ref)`, `e_now` from the
  track's current (flowed) box, `e_ref` from its detection box at its last
  match; `app = 0.0` if either embedding is zero or no reference exists.
  Embedder, crop, determinism flags and timing exactly as in D2
  (`sdb/appearance.py`).
- Compute is reported (owner Ruling "Goal 02 appearance feature …
  compute reported"): per frame decode_ms, embed_ms (and the LK flow cost
  for context), next to the detector's 47–49 ms per call, with every
  result.

## The schedule (attempt 1) — my call, OC-019
`BudgetedTrigger` unchanged. Attempt-1 numbers, set without looking at any
HOTA: `C_max = 4`, `φ = 0.25`, `min_gap = 0` (D1's and D2's attempt-1
numbers), `τ` = 20th percentile (numpy default) of `conf` of reported
tracks at frames ≥ 2 on the 5 dev sequences under phase-0 stride 16,
computed once (run twice, identical), written to the iteration log and
fixed. Config rule `frac_low_conf_app` with keys `tau, phi, c_max,
budget, min_gap, embed_model, embed_device`.

## Fixed-stride comparison
Every frame and stride 16 at all 16 phases with the LK tracker. On dev,
`results/d1_dev_base.csv` is the base (no re-run). On val, all three
schedules run from one detector cache in one invocation.

## Named risk
Look-alike costumes: when a flowed box slides onto a neighbouring dancer,
the crop may still look like the reference, so `app` stays high and the
trigger does not fire where boxes go wrong; and as in D1 the trigger may
spend its credit in bursts. We would see it as a trigger HOTA within noise
of stride 16, and, after a failed attempt, as a Spearman correlation of
`app` with the track's IoU to its best GT box (phase-0 stride 16) no
larger in magnitude than that of frames since the last call.

## Iteration budget — my call, OC-020
- Data: the 5 dev sequences (train1), disjoint from val, the gate data.
- N = 10 attempts, one at a time. Each attempt is one change to the
  schedule: its rule, its inputs, its numbers, or the embedding model that
  feeds `app`. The tracker, detector, association, credit construction
  and 1/16 are fixed. The change and its reason are committed to the
  iteration log before the attempt runs.
- Proxy on dev: (a) mean T ≥ mean E − 5 and (b) (mean T − mean S)/mean S ≥
  0.05, means of per-sequence HOTA, E and S from `results/d1_dev_base.csv`.
- Selection: the first attempt that meets the proxy goes to the gate
  unchanged; no later attempts (practice 6 skip condition kept).
- 10 attempts without the proxy: `Direction-closed`, negative, val not
  run, then the Concept-review due at K. Extending N is the owner's Ruling.
- Duplicate runs, byte-identical CSVs and tracker files, ≤ 4 workers.
- Iteration log: research/designs/2026-11-05-lk-appearance-trigger.iterations.md.

## Proposed Gates (committed with the plan, before attempt 1)
G-0007, G-0008, G-0009: the bars of G-0004..G-0006 (relative gain ≥ 0.05;
T − E ≥ −5.0; bootstrap 2.5th percentile > 0 with
`numpy.random.default_rng(20261105)`, 10,000 resamples), on the raw file
`results/d3_val_gate.csv` (25 DanceTrack val sequences; schedules every |
stride16 | trigger; LK tracker). Validity via `gate_stats validity`. When
an attempt meets the proxy, its commit and config sha256 are pinned in a
Ledger `Ruling` naming G-0007 before val is downloaded. Independent
recomputation (practice 8) before any verdict.

## Scope of claim
A pass licenses: "on DanceTrack val, with this detector and the LK
tracker, at 1 in 16 detector calls, this appearance-consistency trigger
gives higher HOTA than a fixed stride of equal call count, at a measured
extra cost of X ms per frame for the embedding." It does not license
claims of compute savings in general (the embedding runs on every frame),
about other detectors, trackers, budgets or benchmarks, or that appearance
triggering works in general. A fail closes this rule at this budget and,
with K reached, leads to Goal 02's Concept-review.

## Non-goals
- Appearance in association; any change to the LK tracker's boxes or IDs.
- Fine-tuning the detector or the embedding.
- Budgets other than 1/16.
