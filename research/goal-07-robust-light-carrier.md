# Goal Note: A robust light-detector carrier at fixed stride 12 vs the LK tracker at stride 8, on fresh data (SportsMOT)

Date: 2026-11-10 · Status: closed positive within the tested scope, 2026-11-14 (Ledger Goal-closed; D10 passed G-0018 and G-0019; MOTA and DetA below LK stride 8 on val, see the D10 outcome note; D11 closed negative on dev)

Commit this note and record a `Goal-opened` Ledger entry before the
first direction under it (spec §4.6, ADR-0006). The numbers below are
fixed at commit time; changing them is a human Ruling in the Ledger.

## Question
On SportsMOT, can a light-detector carrier with a robustness change keep
HOTA not worse than the LK tracker with the expensive detector on a fixed
stride of 8, within 1 HOTA point and with a real margin? The setup is the
torchvision Faster R-CNN R50-FPN v2 detector (COCO person) called on a
fixed stride of 12 (all 12 phases), and between calls a cheap detector
that only moves existing tracks. The robustness change targets the
identity errors that D9 traded for detection (for example, an appearance
check before a snap). The baseline is LK at stride 8 (all 8 phases). The
carriers' compute per frame is measured and reported.

## What counts as an answer
- Positive: a direction passes its pre-committed gate on SportsMOT val (45
  sequences, never used in this project). The gate is the lower bound of
  the 95% paired bootstrap CI of the per-sequence HOTA difference (new
  carrier, 12-phase mean stride 12 − LK, 8-phase mean stride 8), which must
  be above −1. Each direction's Design Note also states a pre-committed
  identity check against LK stride 8 (IDSW or AssA), as a second gate.
- Negative: K directions close without passing, or a concept review rules
  it refuted. Scope: this expensive detector, the light detectors and
  carriers tried, SportsMOT val, fixed strides 12 and 8.

## Data
- Gate: SportsMOT val (45 sequences; splits_txt/val.txt of the
  MCG-NJU/SportsMOT Hugging Face mirror, revision 1b0b418e). No run,
  cache or look at its labels before a direction's gate is committed and
  its proxy is met.
- Dev: SportsMOT train (45 sequences), disjoint from val.
- Licence: SportsMOT, CC BY-NC 4.0 (non-commercial research use).
- DanceTrack val is not used in this Goal (it was used twice, by G-0015 and
  G-0017).

## Prior evidence
- D9 (Goal 06): research/designs/2026-11-09-light-detector-carrier.outcome.md,
  claim audit clear. On DanceTrack val, G-0017 passed by 0.03 above the
  bar (−0.9691300907283805 > −1). The pass was not robust to a t-interval
  or to removing single sequences. The point estimate against LK stride 8
  was about equal (+0.08 HOTA). MOTA was worse by 2.43 (CI [−4.19, −0.80])
  and IDSW higher by 13.7 per sequence (CI [+5.0, +23.9]). Source:
  research/diagnostics/G-0017_critique_output.txt.
- Goal 06 selection analysis (exploratory dev, DanceTrack train1): an
  oracle carrier that follows GT box size and shape at stride 12 gives an
  exploratory +10.43 CI lower bound against LK stride 8. Source:
  research/designs/2026-11-09-goal06-direction2-selection.md.
- Data provenance: data_manifest/README.md "SportsMOT (Goal 07)".
- SportsMOT: Cui et al., "SportsMOT: A Large Multi-Object Tracking Dataset
  in Multiple Sports Scenes", ICCV 2023 (arXiv 2304.05170); release on
  GitHub MCG-NJU/SportsMOT. It has 45 train and 45 val sequences of
  basketball, football and volleyball, with public train and val GT in
  MOTChallenge format. These facts come from the repository and its
  Hugging Face card; the paper has not been read in full here.

## Stop rules
- Max directions K: 2
- Concept review every M consecutive negative directions: 3
- Resource budget: 10 GPU-hours and calendar time to 2026-11-17

At each concept review the human chooses: continue (the next direction
names which negatives it is designed around), revise the concept (close
this Goal, open a new one), or refuted (close this Goal as negative
within the tested scope).

## Directions
<Appended as they open.>
- 2026-11-10 · research/designs/2026-11-10-gated-light-carrier.md · closed positive within scope 2026-11-12 (D10; G-0018, G-0019 passed)
- 2026-11-13 · research/designs/2026-11-13-reacquire-light-carrier.md · closed negative on the dev pin rule 2026-11-13 (D11; 2 of 10 attempts, no gate evaluated)
