# stream-detection-budget

**English** | [Українська](README.uk.md)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24841574.svg)](https://doi.org/10.5281/zenodo.24841574)

How often does a video stream need the expensive detector when a cheap
tracker carries objects between detections? This repository holds twenty-two
research questions on it, thirteen tested on held-out data and one timed end
to end under gates committed in advance on public multi-object tracking
benchmarks, their code, every acceptance gate, the decision ledger and the
per-sequence results.

Report: [`paper/paper.md`](paper/paper.md) ("Detector Calls and Box Carriers
in Video Multi-Object Tracking: Twenty-Two Research Questions with
Pre-committed Gates, Mostly Negative").

## Findings

All findings hold only for the setup tested: torchvision Faster R-CNN
R50-FPN v2 (COCO person) as the expensive detector (RT-DETR R50 in Goals 17–21
only), a pyramidal
Lucas–Kanade (LK) carrier, MobileNetV3-Large-FPN as the light detector,
HOTA (TrackEval) as the primary metric, and the datasets named.

- **When to call the detector (Goals 01–05).** With the LK carrier on
  DanceTrack, the trigger rules D1 and D3–D6 did not meet their development
  bars (a 5% relative HOTA margin over stride 16 at 1 in 16, or HOTA not
  below stride 8 at 1 in 12). D7, a learned call policy, met its
  development bar on attempt 2 of 2 (after seven D6
  attempts) and then failed its held-out gate, non-inferiority to
  stride 8 by 1 HOTA point on DanceTrack val (G-0015); an advantage over
  stride 12 at about the same calls was not shown.
- **An oracle bound for call timing (Goal 16).** Exploratory, on the 20
  DanceTrack train1 dev sequences, with no gate: an oracle schedule that
  reads ground truth (GT), the GT-selected best of a schedule family scored
  on the same GT, beat the phase-mean stride at 1 in 12 by an exploratory
  +3.12 HOTA (CI [2.16, 4.15]), but the best GT-chosen phase only by an
  exploratory +1.04 (CI [0.45, 1.67]) at 1 in 8, an exploratory +1.01 (CI
  [−0.004, 1.93]) at 1 in 12 and an exploratory +0.34 (CI [−0.67, 1.22])
  at 1 in 16. Its call frames had lower own-detection error than the
  stride's (at 1 in 12, an exploratory 0.1691 against an exploratory
  0.2014), a signal only GT gives, whose share of the gain was not
  measured. By the author's rule the call-timing line was reopened, with
  the exploratory oracle − best-phase contrast at 1 in 12 (about +1 HOTA,
  CI lower bound about 0) taken as the ceiling for a call policy.
- **Carrying boxes between calls (Goals 06–08).** The D10 light carrier at
  stride 12 kept HOTA not worse than LK at stride 8 by more than one point
  on SportsMOT val, with fewer identity switches on average and about two
  thirds of the expensive calls (G-0018, G-0019; a single pre-pinned
  attempt); MOTA and DetA were worse, and no compute claim is made.
- **Improving the carrier (Goals 09–11).** A background-motion mask helped
  plain LK at equal calls on SportsMOT val at stride 12 (G-0029..G-0031;
  configuration best of 2 on dev), showed no detected HOTA
  difference inside D10 (G-0032 failed), and a carrier running NanoTrack
  on each track with an LK fallback where tracks overlap, without D10's
  light detector, passed its three mean-difference gates against D10 on 7
  MOT17 train videos with every bootstrap 95% CI containing zero
  (G-0038..G-0040); no effect of the tracker itself is shown.
- **Cost (Goals 12–13).** D10 runs its light detector on every non-call
  frame. A variant with one light frame per interval failed its quality
  bars on development data, and on DanceTrack val D10 did not show a
  higher HOTA than LK at stride 4 (G-0045 failed), while spending more
  cached detector time per frame there (13.959 against 10.086 ms).
- **Fresh-data replication (Goal 14).** On DanceTrack train2, a split no
  earlier Goal had used (20 sequences, dancers rather than sports), D10 at
  stride 12 against LK at stride 8, both fixed in advance and run once,
  passed the same two bars as in Goal 07: HOTA not worse by more than one
  point (G-0047, CI lower bound 1.091) and fewer identity switches on
  average (G-0048, −16.62 per sequence, fewer on all 20 sequences). Its
  mean HOTA was higher (+1.816, CI [1.091, 2.541]), an observation, not the
  gated direction; DetA and MOTA show no detected difference. The same
  configuration had lower HOTA than LK at stride 4 on DanceTrack val (Goal
  13), and Goal 14 used the stride-8 comparator after that was known. No
  cost claim is made: D10 runs the light detector on about 92% of frames.
- **End-to-end time (Goal 15).** Timed live on the frames of the same 20
  DanceTrack train2 sequences (detector stage, then the whole tracker,
  serially; batch 1, phase 0, one run, one RTX 4070 Ti, torch default detector
  settings), D10 at stride 12
  did not show less time per frame than LK at stride 8 (G-0049 failed, CI
  upper bound 10.758 ms). In this setup it took 10.395 ms per frame more on
  average, more on all 20 sequences, mostly detector time; the tracker
  stage (which also decodes every frame again on the CPU) took about 10 ms
  per frame in every arm. Pipelined or batched deployment was not tested.
- **A stronger expensive detector (Goal 17).** With RT-DETR R50 (COCO-only
  weights) at a score threshold of 0.6, the best of 5 on train1 and not
  separable there from 0.5, on DanceTrack train2 in its second gate use
  (the Faster R-CNN result of Goal 14 there was known): D10 at stride 12
  against LK at stride 8 passed non-inferiority (G-0050, CI lower bound
  1.476 against −1) and had fewer identity switches on average (G-0051,
  −12.00 per sequence), and LK lost HOTA from stride 8 to stride 12
  (G-0052, CI lower bound 1.382 against 0); the rest of the LK stride curve
  is reported, not gated. This is fewer expensive calls, not less compute:
  D10's light detector ran on 91.6% of sequence-phase frames. It is a weak
  replication of Goal 14 on the same sequences (per-sequence differences
  correlate, r = 0.835), not independent evidence, and does not show that
  the stronger detector raised HOTA at strides 8–12 (the gated arms' mean
  HOTA barely moved).
- **The same configuration on unused data (Goal 18).** Fixed and not tuned
  (RT-DETR R50 at 0.6, D10 unchanged), on 40 PersonPath22 videos that no
  part of the study had used, scored on the annotated key frames against
  amodal boxes, one run: D10 at stride 12 against LK at stride 8 failed
  non-inferiority (G-0053, CI lower bound −1.289 against −1; mean −0.846),
  so it was worse than LK at stride 8 (the CI excludes 0) but not shown to
  be worse by more than one point. It had fewer counted identity switches
  (G-0054, −3.69 per video) together with lower DetA and MOTA, not better
  association, and at equal expensive calls it added no detectable HOTA
  over LK at stride 12 (+0.034, CI [−0.553, 0.688]). LK again lost HOTA
  from stride 8 to stride 12 (G-0055, CI lower bound 0.634 against 0). The
  Goal 17 result did not replicate here; why (scene domain, the light
  detector's threshold, key-frame scoring, amodal boxes) is not known.
- **The light detector's threshold and the box type (Goal 19).** The light
  detector's threshold was chosen on 20 further PersonPath22 videos used
  only for development (0.3, the best of 5 in 0.3–0.7), and the same runs
  were scored against both amodal and visible boxes, on 40 further unused
  videos, one run. D10 at stride 12 against LK at stride 8 again failed
  non-inferiority (G-0056, amodal, CI lower bound −1.500 against −1; G-0057,
  visible, −1.677), worse than LK at stride 8 (the CIs exclude 0) but not
  shown to be worse by more than one point; the visible scores rescore the
  same tracker output and are not independent evidence. The pinned
  threshold was not shown better than 0.5 (G-0058, CI lower bound −0.030
  against 0; any difference at most about 0.1 HOTA on these videos).
  Within the tested range, neither setting removed the Goal 18 gap; other
  D10 settings, thresholds below 0.3 and per-frame scoring were not tested.
- **A further unused dataset (Goal 20).** The Goal 18 configuration,
  untuned (RT-DETR threshold 0.6, the best of 5 on DanceTrack train1; D10's
  light threshold kept at 0.5), on 40 videos of the synthetic MOTSynth
  dataset (first 900 frames each, every frame scored), one run: D10 at
  stride 12 kept HOTA within one point of LK at stride 8 (G-0059, CI lower
  bound 0.121 against −1; a reading of it as better rests on a lower bound
  just above 0, and the per-video differences are skewed, mean +0.736 and
  median +0.382, larger on videos where LK at every frame scores higher), had
  fewer counted identity switches (G-0060, −17.716 per video) and higher
  AssA but lower MOTA, so not better tracking overall; LK again lost HOTA
  from stride 8 to stride 12 (G-0061, CI lower bound 1.175 against 0).
  Fewer expensive (RT-DETR) calls, not less compute.
- **An unused real dataset (Goal 21).** The same configuration, untuned
  (RT-DETR threshold 0.6, the best of 5 on DanceTrack train1; D10's light
  threshold 0.5), on 40 of the 62 real Caltech Pedestrians videos with
  enough pedestrians (camera in a moving car; first 900 frames each, every frame scored; a one-frame image shift in five
  recording sets, fixed on other videos after the pre-set alignment check
  failed), one run: D10 at stride 12 was more than one point below LK at
  stride 8 (G-0062 failed, HOTA CI [−2.126, −1.333] against −1), and below
  LK at stride 12 at equal calls (HOTA −0.989); no identity-switch
  difference was shown (G-0063 failed at noise level, +0.016 per video,
  which does not show more switches); LK again lost HOTA from stride 8 to
  stride 12 (G-0064, CI lower bound 0.536 against 0). HOTA is low (median
  20.9 with detection on every frame), the ground truth is not shown to be
  aligned frame for frame, and the 40 videos come from 9 related recording
  sets. Across the three external datasets the non-inferiority bar passed
  on 1 of 3, the synthetic MOTSynth; the datasets differ in more than
  being real or synthetic.
- **Why the external datasets differ: a diagnosis (Goal 22).** Exploratory,
  without a gate, since the 120 videos of Goals 18, 20 and 21 had already
  been used; the decision rule was fixed before the run. With RT-DETR's
  boxes (0.6) in place of the light detector's, D10 at stride 12 was not
  more than one point below LK at stride 8 on PersonPath22 (+1.409, CI [0.949,
  1.953]) and Caltech (−0.055, CI [−0.227, 0.130]) — a diagnostic arm that
  uses the expensive detector on every frame, close to LK with detection on
  every frame. But the substitution gained D10 about 2 HOTA on all three
  sets, MOTSynth included (equal within noise), so the light boxes do not
  explain the contrast. Post hoc, the contrast follows how much LK itself
  loses from every frame to stride 8 (5.04 HOTA on MOTSynth, 1.16 on
  PersonPath22, −0.64 on Caltech); this is a hypothesis on used data.

Summaries, each claim-audited:
[`research/summary-2026-11-06-goals-01-04.md`](research/summary-2026-11-06-goals-01-04.md),
[`research/summary-2026-11-07-goal-05.md`](research/summary-2026-11-07-goal-05.md),
[`research/summary-2026-12-01-goals-06-12.md`](research/summary-2026-12-01-goals-06-12.md),
[`research/summary-2026-12-01-goal-13.md`](research/summary-2026-12-01-goal-13.md);
Goal 14: [`research/designs/2026-12-02-d20-replication-train2.outcome.md`](research/designs/2026-12-02-d20-replication-train2.outcome.md);
Goal 15: [`research/designs/2026-12-03-d21-end-to-end-time.outcome.md`](research/designs/2026-12-03-d21-end-to-end-time.outcome.md);
Goal 16: [`research/designs/2026-12-07-d22-call-timing-oracle.outcome.md`](research/designs/2026-12-07-d22-call-timing-oracle.outcome.md);
Goal 17: [`research/designs/2026-12-08-d23-rtdetr-pipeline.outcome.md`](research/designs/2026-12-08-d23-rtdetr-pipeline.outcome.md);
Goal 18: [`research/designs/2026-12-09-d24-personpath22-replication.outcome.md`](research/designs/2026-12-09-d24-personpath22-replication.outcome.md);
Goal 19: [`research/designs/2026-12-10-d25-personpath22-threshold-visible.outcome.md`](research/designs/2026-12-10-d25-personpath22-threshold-visible.outcome.md);
Goal 20: [`research/designs/2026-12-18-d26-motsynth-replication.outcome.md`](research/designs/2026-12-18-d26-motsynth-replication.outcome.md);
Goal 21: [`research/designs/2026-12-23-d27-caltech-replication.outcome.md`](research/designs/2026-12-23-d27-caltech-replication.outcome.md);
Goal 22: [`research/designs/2026-12-25-d28-light-detector-cause.outcome.md`](research/designs/2026-12-25-d28-light-detector-cause.outcome.md).

## How the results were obtained

- Each question is a Goal note (`research/goal-*.md`); each attempt to
  answer it is a direction with a design note (`research/designs/`).
- Each acceptance gate is a TOML file in `research/gates/`, committed to git
  before its candidate arm ran on the gate data (a reference arm could
  come from an earlier run, e.g. LK stride 8 in G-0017). Evaluated gates carry a `[result]`
  table with the value, the command that recomputes it from a committed raw
  file, and a blind recomputation written by a separate agent.
- Settings were iterated only on development splits, under attempt budgets
  and pin rules; held-out gate data were run once, after a recorded pin.
- Every decision of the author, every results critique and every claim
  audit is an entry in the append-only `research/LEDGER.md`; design calls
  delegated to the agent are in `research/decisions-log.md`; process notes
  (runs, lost compute, review rounds) are in `research/process-log.md`.

## Commit hashes

This repository's history was rewritten before publication to change
the commit author and to remove co-author lines from commit messages;
file contents are unchanged. Commit hashes quoted in
`research/` (the Ledger, gate records, process log) refer to the original
history; `research/commit-map.txt` maps each original hash to its
published one. Because of this, `gate_check.py check` from the
research-orchestrator plugin cannot verify the Gate-committed records of
this copy directly.

Work added after the first publication (from Goal 14 on, 2026-12-02) is
copied into this repository as content. Commit hashes that research/
quotes for that work belong to the working history and are not in the
map; the files they name are here.

## Repository layout

| Path | Contents |
|---|---|
| `sdb/` | Pipeline: detection caches, LK and other carriers, schedules, runner, TrackEval wrapper, gate statistics |
| `scripts/` | Run scripts (dev attempts, gate runs, caches) |
| `configs/` | Pinned and tried configurations |
| `results/` | Per-(schedule, phase, sequence) metric CSVs with `.meta.json` (inputs, checksums, commit) and timing files |
| `research/` | Goals, designs, gates, ledger, decisions log, process log, diagnostics, summaries |
| `paper/` | Report, bibliography, figure data |
| `data_manifest/` | Checksums of every download and detection cache |
| `third_party/TrackEval/` | Vendored TrackEval at commit 12c8791 (MIT) |
| `tests/` | Unit and golden tests (`pytest`) |

## Reproducing

1. Python 3.12, CUDA 12.4 GPU; `python -m venv .venv && .venv/bin/pip install -r requirements.txt`.
2. Download the datasets from their providers into `data/` (layout and
   checksums in `data_manifest/README.md`): DanceTrack
   (https://github.com/DanceTrack/DanceTrack; train1, train2 and val), SportsMOT
   (https://github.com/MCG-NJU/SportsMOT), MOT17
   (https://motchallenge.net/data/MOT17/), PersonPath22
   (s3://tracking-dataset-eccv-2022/dataset/: annotation/anno_amodal.zip,
   raw_data/videos.zip and, for Goal 19, annotation/anno_visible.zip), MOTSynth
   (https://motchallenge.net/data/: MOTSynth_mot_annotations.zip; the 40 videos
   are read one by one from MOTSynth_1/2/3.zip by `python -m sdb.motsynth`),
   Caltech Pedestrians (https://data.caltech.edu/records/f6rph-90m20:
   data_and_labels.zip; the 40 videos are read from it by HTTP range
   requests by `python -m sdb.caltech`).
3. Build the detection caches with the cache scripts in `scripts/`
   (e.g. `scripts/d10_caches.sh`, `scripts/d16_caches.sh`) and check them
   against `data_manifest/README.md`.
4. Re-run any direction with its script (e.g. `scripts/d19_val.sh`) and
   recompute any gate with the `recompute_cmd` in its `[result]` table,
   e.g. `.venv/bin/python -m sdb.gate_stats G-0045 results/d19_val_d10.csv results/d19_val_lk4.csv`.
5. `.venv/bin/python -m pytest -q` runs the test suite.

Results were computed on one RTX 4070 Ti under WSL2. Every job whose
numbers fed a decision ran twice; tracker and evaluation outputs were
accepted only when byte-identical, and detection caches when boxes and
scores matched within 0.01 px and 1e-4 (the diagnosis variants of one
early direction ran once).

## Data and models

Datasets and model weights are not included and are not covered by this
repository's licences. Each dataset is available from its provider under
its own terms, which may restrict redistribution or commercial use; check
them before use (PersonPath22, for example, is CC BY-NC 4.0, and its
authors ask that it not be used to identify people; MOTSynth is CC BY-NC-SA 3.0; Caltech Pedestrians is CC BY 4.0). Model weights come from torchvision and the OpenCV model
zoo and the NanoTrack repository and, for RT-DETR R50, Hugging Face (sources and checksums in
`data_manifest/README.md`).

## Licence and citation

Code: MIT (`LICENSE`). Texts, documentation and result tables: CC BY 4.0
(`LICENSE-TEXTS.md`). Citation metadata: `CITATION.cff`.
Archived on Zenodo: DOI [10.5281/zenodo.24841574](https://doi.org/10.5281/zenodo.24841574)
(all versions; v1.0 is 10.5281/zenodo.24841575).
