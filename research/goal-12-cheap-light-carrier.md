# Goal Note: A cheaper D10 light carrier at fixed stride 12 vs the LK tracker at stride 8, quality and detector time (gates on MOT17 train)

Date: 2026-11-30 · Status: closed negative within the tested scope, 2026-12-01 (Ledger Goal-closed; D18 negative on the dev pin rule, 3 of 3 attempts with one light frame per interval, each failing the HOTA CI bound and the IDSW condition; MOT17 train not used; outcome note research/designs/2026-11-30-sparse-light-carrier.outcome.md)

Commit this note and record a `Goal-opened` Ledger entry before the
first direction under it (spec §4.6, ADR-0006). The numbers below are
fixed at commit time; changing them is a human Ruling in the Ledger.

## Question
Goal 07 found that the D10 carrier (configs/d10_attempt01.json: LK tracks
re-anchored to a light detector, with an ambiguity veto) at a fixed stride
of 12 keeps HOTA not worse than the LK tracker at stride 8 by more than 1
point (CI lower bound > −1) on SportsMOT val. D10 runs its light
detector on every non-call frame, so it saves calls of the expensive
detector but, by the exploratory SportsMOT-train cached timings below, not
detector time.
Can a variant of the D10 carrier that runs the light detector on fewer
frames keep that quality against LK at stride 8 while spending less
detector time per frame than LK at stride 8?

Setup: the torchvision Faster R-CNN R50-FPN v2 detector (COCO person) as
the expensive detector; the MobileNetV3-Large-FPN detector (COCO person)
as the light detector. Candidate: stride 12, all 12 phases. Base: LK at
stride 8, all 8 phases.

## What counts as an answer
- Positive: the direction passes all three pre-committed gates on MOT17
  train (gate data); per sequence, 12-phase mean candidate − 8-phase mean
  LK stride 8, then the mean over the 7 videos:
  - mean HOTA difference > −1;
  - mean IDSW difference ≤ 0;
  - mean detector time per frame of the candidate < that of LK stride 8.
  Detector time per frame of a run = (expensive calls × the expensive
  cache's mean ms per frame + light-detector frames × the light cache's
  mean ms per frame) / frames, from the `ms_per_frame` arrays of the
  detection caches (RTX 4070 Ti, batch 1, frame 1 excluded). The LK step
  (CPU, in both arms) is not counted. The 95% paired bootstrap CI of each
  difference, MOTA and DetA are reported, not gated.
- Negative: a gate fails, or the direction closes without passing. Scope:
  these detectors, the configuration pinned on dev, MOT17 train (7
  videos), stride 12 against stride 8, detector time from cached timings.

## Data
- Dev: SportsMOT train (45 sequences), caches runs/dets/sportsmot_train
  and runs/dets_light/sportsmot_train. Up to 3 dev attempts; one
  configuration is pinned for the gates.
- Gate: MOT17 train, the 7 videos, caches runs/dets/mot17_train and
  runs/dets_light/mot17_train (sha256 in data_manifest/README.md). Second
  use: Goal 11 used it once (G-0038..G-0040, D17 against the D10 carrier
  at stride 12); no LK stride 8 run and no run of this Goal's direction
  has touched it. Nothing of the direction runs on it before its pin
  Ruling.
- MOT17 is a different domain from the dev data, so a pass is a transfer
  result.

## Prior evidence
- D10 (Goal 07): on SportsMOT val, G-0018 passed (HOTA CI lower bound
  −0.15093653766785042 > −1) and G-0019 passed (IDSW
  −3.7425925925925925 ≤ 0), the D10 carrier at stride 12 against LK at
  stride 8; the outcome note
  (research/designs/2026-11-10-gated-light-carrier.outcome.md, claim
  audit clear) reports lower MOTA and DetA than LK stride 8 on the same
  runs and makes no compute claim.
- The light cache covers every frame (28,574 frames of SportsMOT train,
  the same count as the expensive cache), and D10 reads it on every
  non-call frame (sdb/track.py, carrier "light").
- Cached timings on SportsMOT train (dev data, frame 1 excluded;
  `.venv/bin/python research/diagnostics/g12_cache_timing.py`, output
  research/diagnostics/g12_cache_timing_output.txt): the expensive detector an exploratory 61.77 ms per frame
  (median an exploratory 42.32), the light detector an exploratory
  12.05 ms per frame. From these means, the expensive mean / 8 is an
  exploratory 7.72 ms and the expensive mean / 12 plus the light mean an
  exploratory 17.19 ms (an approximation of the detector time per frame
  defined above).
- The D10 outcome note's Compute section reports the cached detector
  timings (an exploratory 12.39 ms per frame for the light detector and
  an exploratory 43.13 ms per call for the expensive one on val, "other
  jobs shared the host while the val caches were made"), notes that the
  light detector runs on every non-call frame, and makes no compute claim.
- Goal 11 (closed 2026-11-30): the D10 carrier's `flow_ms` covers the LK
  step only; the light detector's time was never counted in Goal 11's
  `flow_ms` timings (Ledger Ruling 2026-11-30 "Final review: timing is not
  a cost ratio").

## Risks
- Gate power: 7 videos; the gates are means, and a pass can sit inside
  the noise; the CIs are reported next to them.
- The detector-time gate uses cached per-frame timings from one machine
  at batch 1; it says nothing about other hardware, batching, or the LK
  step's CPU time.
- Arithmetic bound from the dev timings above: with the expensive
  detector at stride 12 (an exploratory 5.15 ms per frame), the light
  detector can run on at most an exploratory 0.214 of frames before the
  candidate is slower than LK stride 8; quality may not survive that.
- Timing noise in the caches: on SportsMOT train the expensive detector's
  mean (an exploratory 61.77 ms) is well above its median (an exploratory
  42.32 ms) and above the val mean (an exploratory 43.13 ms);
  data_manifest/README.md records that other jobs shared the host during
  the val expensive-detector B pass, and the cause of the train mean-median
  gap was not tested, so cached means may move with host load. The light budget above
  depends on the expensive detector's mean, and the time gate on MOT17
  uses the MOT17 caches' means as recorded.
- Domain shift from SportsMOT (dev) to MOT17 (gate).

## Stop rules
- Max directions K: 1
- Concept review every M consecutive negative directions: 3
- Resource budget: up to 3 dev attempts (each about 3.5 h for the A and
  B passes, by the D15 dev runs in research/process-log.md); no
  training; calendar time to 2026-12-05.

At each concept review the human chooses: continue (the next direction
names which negatives it is designed around), revise the concept (close
this Goal, open a new one), or refuted (close this Goal as negative
within the tested scope).

## Directions
<Appended as they open. Each line: date · Design Note path · outcome.>
- 2026-11-30 · research/designs/2026-11-30-sparse-light-carrier.md · closed negative 2026-12-01 on the dev pin rule (D18; 3 of 3 attempts with one light frame per interval, each failed the HOTA CI bound and the IDSW condition; MOT17 not used)
