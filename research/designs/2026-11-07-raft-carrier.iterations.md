# Iteration log — D8 (Goal 06, direction 1): RAFT-small dense-flow box carrier at stride 12

Design Note: research/designs/2026-11-07-raft-carrier.md
Plan: docs/superpowers/plans/2026-11-07-d8-raft-carrier.md
Dev: all 20 train1 sequences. Dev base: results/d8_dev_base.csv. Budget N = 10. Proxy: lower bound of the 95% paired bootstrap CI (seed 20261107) of per-sequence RAFT stride-12 mean − LK stride-8 mean > −1 (`python -m sdb.gate_stats proxy-d8`).

## Dev base (Task 2)
- scripts/d8_base.sh (code @ f6156d7): exit 0; 400 rows; CSV and tracker files
  A == B (sha256 4ade88ba93b1c67bcb1e579701ee67a60d2143d137577f54cbe165584b4b0a85);
  A 11:20, B 12:02.
- Means over the 20 sequences of per-sequence HOTA (exploratory dev): LK stride 8
  (8-phase mean) an exploratory 27.50, LK stride 12 (12-phase mean) an
  exploratory 26.15.

## Flow cache train1 (Task 2)
- scripts/d8_flow.sh train1 <20 dev sequences> (code @ 48f4553), 2026-11-09:
  exit 0; 20 + 20 files; A == B, max abs diff 0.0 on every sequence; wall
  38 min 42 s for both passes; mean 39.0 ms per frame pair at scale 0.5.
  Checksums in data_manifest/README.md. A first pass A on 2026-11-07 ended
  at sequence 19 of 20 and was discarded (process-log, lost compute).

## Attempt 01
- Change: none (as designed): raft, flow_scale 0.5, 12 updates, inner 0.8,
  scale_est true, median.
- Config: configs/d8_attempt01.json, sha256 5d4dd4ef997300a5ac5b269d348cd6013aef92b65c07f219250660e63523a9e0.
- Run: scripts/d8_attempt.sh 01 (2026-11-09).
- Outcome (exploratory dev): proxy NOT met. Code @ 625c881; exit 0; wall
  11 min 34 s for A and B; 240 rows; CSV and tracker files A == B (sha256
  7cb40610f0d7701012aa2bbe0b42f7e92b3d9130afc02b05137b89646294482a).
  proxy_d8_mean_diff an exploratory −3.31, proxy_d8_ci_lower an exploratory
  −4.19 (bar > −1). Means over the 20 sequences: RAFT stride 12 HOTA an
  exploratory 24.19 (DetA 48.20, AssA 13.07, IDSW 179.4) against LK stride 12
  26.15 (49.09, 14.99, 158.9) and LK stride 8 27.50 (51.89, 15.74, 167.0).
  RAFT is below LK at the same stride 12 on 19 of 20 sequences (exploratory).
- Diagnosis (scripts/d8_carrier_diag.py → research/diagnostics/d8_attempt01_carrier_diag_dev.txt;
  exploratory dev, dev GT for diagnosis only): carrier only, GT boxes carried
  12 frames from a start every 24 frames (7,679 boxes at k = 12). Mean IoU with
  GT at k = 12: LK 0.647, RAFT 0.627; scale error the same or smaller for
  RAFT (mean |log area ratio| 0.233 vs 0.244); the loss is centre drift
  (0.181 vs 0.164 box sides), largest on boxes clear of other people (0.162
  vs 0.135). On the 3,939 boxes whose GT centre moved ≥ 0.15 side in 12
  frames, the carried centre covered a median 0.30 of the GT motion for RAFT
  against 0.54 for LK (projection; a scratch script, not kept). Reading: the
  64 samples on the inner 80% of a person box include much background, where
  RAFT's flow is reliable and near zero; the median follows it. LK drops many
  such points (status or FB error), so its median leans on the person.

## Attempt 02
- Change (from 01): inner 0.8 → 0.5 (my call, OC-081).
- Reason: attempt 01 under-follows motion (median 0.30 of GT motion); a grid
  on the central half of the box samples more of the person and less
  background. Within the Design Note's config keys; no code change.
- Config: configs/d8_attempt02.json, sha256 c9550429dfb89e9881e888302054a3a83d8bb3f9b4e54e291c079529308db05c.
- Run: scripts/d8_attempt.sh 02.
- Outcome (exploratory dev): proxy NOT met. Code @ 6a916dd; exit 0; wall
  11 min 23 s for A and B; 240 rows; A == B (sha256
  5c5043a8b9c4fb615a2590889684d4f98e084feb0ea1931995f2647a8d6ed0b8).
  proxy_d8_mean_diff an exploratory −1.84, proxy_d8_ci_lower an exploratory
  −2.62 (bar > −1). Means: HOTA an exploratory 25.66 (DetA 48.82, AssA 14.51,
  IDSW 163.5), above attempt 01 on 18 of 20 sequences, still below LK stride 12
  (26.15; above it on 5 of 20).
- Diagnosis (research/diagnostics/d8_attempt02_carrier_diag_dev.txt; exploratory
  dev): centre drift at k = 12 now equals LK's (0.163 vs 0.164 box sides); scale
  error is worse than LK's (mean |log area ratio| 0.260 vs 0.244). From GT alone
  (inline script, not kept), a box that keeps its size between calls would have
  0.234 at k = 12 (0.160 at k = 4): on these clips neither carrier's scale
  estimate beats not estimating scale, and the smaller grid of attempt 02 makes
  RAFT's estimate noisier.

## Attempt 03
- Change (from 02): scale_est true → false (my call, OC-082).
- Reason: attempt 02's remaining carrier error is scale; keeping the box size
  between calls is better than either estimate on dev GT (0.234 vs 0.260).
  Within the Design Note's config keys; no code change.
- Config: configs/d8_attempt03.json, sha256 ec805bf902d4e4667219d012e0f06b2a2975d1b400e8f2a1f04d65d7a72d0d81.
- Run: scripts/d8_attempt.sh 03.
- Outcome (exploratory dev): proxy NOT met. Code @ d40714d; exit 0; wall
  6 min 36 s for A and B; 240 rows; A == B (sha256
  7ccab63c4250e76c735956ef437b0c2269193ef21d31e11e75cd039d4ffdb369).
  proxy_d8_mean_diff an exploratory −1.94, proxy_d8_ci_lower an exploratory
  −2.67 (bar > −1). Means: HOTA an exploratory 25.56 (DetA 48.67, AssA 14.52,
  IDSW 164.2); within 0.1 of attempt 02 (above it on 8 of 20); below LK
  stride 12 (26.15; above it on 8 of 20).
- Reading: the scale estimate was not what held attempt 02 back. For scale:
  the same proxy statistic with LK stride 12 in place of the attempt gives an
  exploratory −1.35 (mean) and −1.86 (CI lower) on these 20 sequences, so a
  carrier must beat LK at the same stride by roughly 0.9 HOTA (mean) to meet
  the proxy; the best attempt so far (02) is 0.49 below LK stride 12.

## Note (2026-11-09, after closure)
- The projection gain (attempt 01) and the frozen-size error (attempt 02
  diagnosis), first computed with scripts not kept, were recomputed with the
  tracked scripts/d8_carrier_gain.py: research/diagnostics/d8_attempt01_carrier_gain_dev.txt
  gives the same values (RAFT median 0.300, LK 0.538; frozen size 0.234 at
  k = 12; exploratory dev).
- Correction to the attempt 03 reading: "a carrier must beat LK at the same
  stride by roughly 0.9 HOTA (mean)" compared CI lower bounds, not means. On
  this statistic LK stride 12 itself is an exploratory 0.86 short of the bar
  (CI lower −1.86; mean difference −1.35); found by the claim audit of the
  outcome note.
