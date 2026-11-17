# Design Note: D13's background-masked LK, fixed configuration, against plain LK at stride 12 on SportsMOT val

Date: 2026-11-17 · Status: approved by the owner after one builder-check round (calls OC-113, OC-114)
Goal: research/goal-09-masked-lk-vs-lk12.md (direction 1 of K = 1, "D14")

## Hypothesis
On SportsMOT val (45 sequences), with the torchvision Faster R-CNN R50-FPN
v2 detector (COCO person) at a fixed stride of 12 (all 12 phases, the same
calls for both arms), the LK tracker with carrier "lkb" and
configs/d13_attempt01.json (bg_tol 1.0, fg_min 0.25; sha256
3733d9533811f55ef2b95ba98a8deed19ae8c621c54cff40b9ce0c3320c7444c), against
the plain LK tracker of `sdb/track.py`, per-sequence 12-phase means:
1. has a HOTA difference whose 95% paired bootstrap CI lower bound is
   above 0;
2. has a higher MOTA on average;
3. has no more identity switches on average.

## Grounding: what was actually read or run
- Carrier "lkb" in `sdb/track.py` (`background_motion`, `masked_flow_box`,
  `run_sequence(carrier="lkb")`), written and reviewed for D13; `sdb/`
  is unchanged since the D13 attempt 01 commit
  ac681d10e803004711d53dd950a0dd6f86cd168e (`git rev-parse
  ac681d1:sdb HEAD:sdb` both e1be05bb29233dca16c44590077047aba2f9f9d1).
- D13 attempt 01 (results/d13_dev_attempt01.csv, meta git_commit
  ac681d10e803004711d53dd950a0dd6f86cd168e) against LK stride 12
  (results/d10_dev_base.csv) on the 45 SportsMOT train sequences:
  research/diagnostics/goal09_dev_vs_lk12_output.txt (exploratory dev; the
  configuration is the best of 2 on these sequences).
- results/d10_val_lk.csv has only stride8 rows (360): there is no LK
  stride-12 val arm; it is run here with the unchanged LK path.
- The SportsMOT val R50 cache runs/dets/sportsmot_val exists (used by D10
  and D11; dets_sha256 recorded in results/d10_val_lk.csv.meta.json).

## Named risk
The dev gain was measured on the sequences the configuration was chosen
on (best of 2), and both D13 attempts were above LK stride 12, so selection
bias is small but not zero. The val gain could be smaller; the HOTA bar
(CI lower > 0) then fails while the mean stays positive. We would see a
positive mean HOTA difference with a CI lower bound at or below 0.

## Other risks
- Host instability (Raptor Lake): runs pinned with `taskset -c 0-6,8-11`,
  every arm computed twice, A == B required, resume on a crash.
- Val is used a second time (first G-0018, G-0019); a third Goal on it
  would weaken its independence further.

## Iteration budget
None. The configuration is fixed by the owner's Ruling (2026-11-17,
"Goal 09: ..."): no dev attempt is run. The pin Ruling for G-0029 records
that owner choice (my call: the Orchestrator writes it, citing the owner's
Ruling; no new owner decision is needed). It is written after the gates
and the code are committed, under a heading containing "pinned for
G-0029", and quotes the config sha256 and the 40-hex commit above; the
val script's guard checks exactly that (as D13's pin guard), not the
commit order, which the Ledger and git history show.

## Runs (my calls, OC-113..OC-114)
- scripts/d14_val.sh: on the 45 SportsMOT val sequences (sorted listing),
  stride12 only, ≤ 4 workers, pinned as above, each arm A and B:
  (1) `--tracker lk` → results/d14_val_lk12.csv; (2) `--tracker lkb
  --carrier-config configs/d13_attempt01.json` → results/d14_val_lkb.csv;
  540 rows each; CSV and tracker files A == B; dets_sha256 equal across
  arms and to results/d10_val_lk.csv's meta. Resume with D14_RESUME=1.
- Guard: the pin Ruling heading "pinned for G-0029" quoting the config
  sha256 and commit ac681d10e803004711d53dd950a0dd6f86cd168e; `sdb/` at
  HEAD equal to that commit's `sdb/` except `sdb/gate_stats.py` (where the
  gate modes are added).
- `sdb.gate_stats` modes G-0029, G-0030, G-0031 (CAND LK12), both files
  stride12 with exactly 12 phases for the same 45 sequences, else the
  failing sentinel.

## Proposed Gates (SportsMOT val; per sequence, 12-phase mean of results/d14_val_lkb.csv − 12-phase mean of results/d14_val_lk12.csv, both stride12)
- G-0029 (HOTA): lower bound of the 95% paired bootstrap CI, seed
  20261117, 10,000 resamples, numpy percentile 2.5, > 0. HOTA is the
  per-row HOTA column of the CSVs (TrackEval per sequence and phase),
  averaged over the 12 phases; the 45 sequences are the resampling unit,
  as G-0026.
- G-0030 (MOTA): mean difference > 0.
- G-0031 (identity): mean IDSW difference ≤ 0.
- Sentinels: −1e9 (G-0029, G-0030) or +1e9 (G-0031) unless both files
  have exactly 12 stride12 rows (phases 0..11) for the same 45 sequences.
  Bars from the owner's Goal 09 Ruling; DetA reported, not gated.

## Scope of claim
A pass of all three licenses: "on SportsMOT val, with this detector at a
fixed stride of 12, the LK tracker whose step drops grid points that move
like the background outside the track boxes (bg_tol 1.0, fg_min 0.25)
has higher HOTA (95% CI lower bound above 0), higher mean MOTA and no more
identity switches on average than the same LK tracker without the mask;
DetA reported, not gated". It does not license claims about call savings,
other strides, other configurations, detectors or datasets, or camera
motion compensation in general.

## Non-goals
- Any change to the carrier, its configuration, the detector or the
  schedule; a comparison with LK stride 8 (Goal 08 answered that within
  its scope).
