# Goal 07, direction 2: selection analysis

Date: 2026-11-13 · Owner request: "побудуй план перевірки всіх гіпотез по черзі,
та після цього виберемо напрямок що найбільше перспективно дозволяє підійти до
отримання результату" (Ruling 2026-11-12 "Goal 07 direction 2: selection
analysis on dev before the Design Note"). Plan:
docs/superpowers/plans/2026-11-12-goal07-dir2-selection.md.

All numbers below are exploratory dev numbers: SportsMOT train, 45 sequences,
stride-12 phases 0, 4 and 8. Val was not touched. The D10 carrier
(configs/d10_attempt01.json) was replayed unchanged. Its tracker files are
byte-identical to the D10 dev attempt at those phases. The oracles read dev
GT; their rows are bounds, not results of any candidate. Every replay ran
twice (A == B).

The comparison point is LK at stride 8, averaged over its 8 phases, from
research/diagnostics/d10_error_decomp.csv. That file holds the same values
as results/d10_dev_base.csv. The direction-2 bars are MOTA and DetA not
lower than LK stride 8 on average (Ruling 2026-11-12 "Goal 07 direction 2:
MOTA and DetA not lower on average than LK stride 8").

## 1. Why D10's boxes slide off (H0–H5)

Source: research/diagnostics/goal07_dir2_events_A_output.txt (script
research/diagnostics/goal07_dir2_events.py).

**Definitions.**
- A track's own person is the GT id matched to its reported box at its last
  expensive-detector call.
- An event is a non-call frame where a reported track's box has IoU < 0.5
  with its own person, while that person is present.

**H0: the plan's stop rule is not triggered, but the premise is not
tested.**
- Summed over the 45 sequences, D10 has an exploratory 22,409 events (mean
  over the three phases). That is about 3 times its exploratory excess of
  7,367 FN and 7,655 FP over LK stride 8. So events are not fewer than half
  of that excess, which is the plan's stop rule.
- LK stride 8 has events of its own, which were not counted. Whether these
  events account for the excess over LK was therefore not tested.

**Classes.** Shares of an exploratory 67,227 events over all three phases.
Each event is counted once, checked in the order H4, H1, H2, H3:

| Class | Meaning | Share (exploratory) |
|---|---|---|
| H4 | D10 snapped the track to a light box with IoU < 0.5 with its own person | 29.4% |
| H1 | the own person's light box was paired with the track, and the ambiguity veto blocked it | 6.5% |
| H2a | the own person's light box (score ≥ 0.5) has IoU 0.3 or more with the track's box, but was not snapped | 21.2% |
| H2b | as H2a, IoU 0.1–0.3 | 8.5% |
| H2c | as H2a, IoU below 0.1 | 5.5% |
| H2taken | the own person's light box was snapped to another track | 3.1% |
| H3low | the best light box covering the person (IoU ≥ 0.5) has score 0.2–0.5 | 6.6% |
| H3vlow | covered (IoU ≥ 0.5) only by a cached light box with score below 0.2 | 2.3% |
| H3none | no cached light box (the cache keeps scores ≥ 0.05) has IoU ≥ 0.5 with the person | 16.9% |

- H2 together is an exploratory 38.2%, H3 together an exploratory 25.8%
  (from the counts, not from the rounded shares).
- H4 includes both a snap onto another person's box and a snap onto the own
  person's box when the light box itself is too loose. This analysis does
  not separate the two.

**H5: the event rate rises with the frames since the last call.** Events
per reported track with its own person present:
- an exploratory 0.022 on the first frame after a call;
- an exploratory 0.140 on the eleventh;
- a steady rise in between.

This could be tracks that slid off staying off until the next call; that
was not measured per track, and whether LK drift itself grows was not
isolated.

## 2. What each fix could reach at most (oracles O1–O5)

Source: research/diagnostics/goal07_dir2_oracles_A_output.txt (script
research/diagnostics/goal07_dir2_oracles.py). Each oracle is D10 plus one
GT-guided change:
- **O1:** a vetoed pair is snapped when its light box is the own person's.
- **O2:** a track D10 did not snap is snapped to its own person's light box
  (score ≥ 0.5, IoU ≥ 0.5 with the person), whatever its overlap with the
  track, if no other track took that box.
- **O3:** O2 with score ≥ 0.2.
- **O4:** O1 + O2 + O3, with every H4 snap undone.
- **O5:** ceiling: every reported track takes its own person's GT box
  between calls.

O1–O3 act on every eligible track, not only on event tracks, as a real fix
would (Ledger Ruling 2026-11-13 "Goal 07 direction 2 selection analysis:
classifier and oracle definitions"). Per-sequence means of the phase means; the
differences are paired over the 45 sequences.

| Arm (exploratory; oracle rows are bounds) | HOTA | DetA | LocA | MOTA | IDSW | MOTA − LK s8 (seq. lower) | DetA − LK s8 (seq. lower) |
|---|---|---|---|---|---|---|---|
| LK stride 8 | 25.87 | 21.80 | 80.85 | −243.14 | 78.7 | — | — |
| D10 | 25.55 | 21.34 | 79.71 | −248.65 | 74.5 | −5.51 (40/45) | −0.47 (35/45) |
| O1 veto | 25.70 | 21.27 | 79.51 | −247.00 | 69.7 | −3.86 (39/45) | −0.53 (37/45) |
| O2 reach | 27.49 | 21.55 | 79.69 | −242.87 | 52.2 | +0.27 (17/45) | −0.25 (32/45) |
| O3 reach, score ≥ 0.2 | 27.80 | 21.59 | 79.66 | −241.78 | 49.1 | +1.36 (12/45) | −0.21 (30/45) |
| O4 all + undo H4 | 28.04 | 21.66 | 79.71 | −238.35 | 47.1 | +4.80 (2/45) | −0.14 (29/45) |
| O5 GT boxes | 38.27 | 28.07 | 97.83 | −234.20 | 30.6 | +8.94 (0/45) | +6.27 (0/45) |

Against D10 itself the MOTA bounds are:

| Oracle | MOTA vs D10 (exploratory bound) | Sequences lower |
|---|---|---|
| O1 | +1.65 | 1/45 |
| O2 | +5.78 | 0/45 |
| O3 | +6.87 | 0/45 |
| O4 | +10.30 | 0/45 |

## 3. Reading

- **MOTA.** On dev, at 3 phases, three snap oracles are above LK stride 8
  on mean MOTA:
  - O4 at an exploratory bound of +4.80, lower on 2 of 45 sequences;
  - O3 at an exploratory bound of +1.36, lower on 12 of 45;
  - O2 at an exploratory bound of +0.27, lower on 17 of 45.
  
  The val
  gate averages 12 phases on other data, and a real fix picks boxes
  without GT. So these bounds show room on dev, not that the bar will be
  met.
- **DetA.** None of the snap oracles O1–O4 reaches LK stride 8 on DetA.
  The best is O4, an exploratory bound of −0.14, lower on 29 of 45
  sequences. Only O5, which uses GT boxes, is above it.
  - Compared with LK stride 8, O4 has:
    - LocA lower by about 1.1 (an exploratory 79.71 against 80.85);
    - DetRe an exploratory 70.10 against 71.23;
    - DetPr an exploratory 22.82 against 23.03.
  - The cause of the DetA gap was not isolated.
  - Fixes that keep the same light detector but change the box itself
    (blending the light box with the LK box, or refining it) were not
    tested.
- **Identity.** O1–O4 lower IDSW further, an exploratory −8.9 to −31.6
  per sequence against LK stride 8.
- **Veto (H1, O1).** Worth little for MOTA: an exploratory bound of +1.65
  over D10. It also gives an exploratory −4.8 IDSW and +0.16 HOTA over D10.
- **Levers for MOTA.** These are differences between bounds, and they are
  not additive:
  - re-catching tracks that slid off (H2, O2): an exploratory bound of
    +5.78 over D10;
  - O4 over O3: an exploratory +3.43. O4 adds both the O1 veto fix and
    the H4 undo to O3;
  - lower light scores (O3 over O2): an exploratory +1.09.
  - For the H3none share (an exploratory 16.9%), no cached light box
    reaches IoU 0.5 with the person, so snap-based oracles cannot help.

## 4. Candidates with the same light detector

1. **Re-acquisition with a consistency check (H2 + H4; nearest oracle
   O4).** This is the recommended option.
   - Between calls, match each track to light boxes with a wider gate than
     IoU 0.5 (for example a centre-distance or IoU ≥ 0.1 gate, scaled by
     the frames since the call).
   - Accept a snap only when it is unambiguous, and when the light box
     agrees with the track's LK-moved box in size and aspect ratio. That
     check is meant to reject the H4 snaps.
   - Together H2 and H4 are an exploratory 67.7% of the events.
   - Its nearest oracle, O4, is above LK stride 8 on MOTA but not on DetA
     (an exploratory bound of −0.14).
2. **Re-acquisition only (H2; oracles O2/O3).** Simpler. Its MOTA bounds
   over LK stride 8 are an exploratory +0.27 to +1.36. In my judgement that
   is too thin for a real fix to clear the bar; this was not measured.
3. **Reserve: veto refinement (H1; oracle O1).** Small for MOTA on its own.

## 5. What this does not settle

- **The DetA bar.** No snap oracle reaches it, and box-changing fixes with
  the same light detector were not tested. The choice belongs to the owner:
  - keep the DetA bar and try a box-changing fix (blending or refinement
    with the same light detector, or a different light detector);
  - or keep candidate 1 and drop or relax the DetA bar.
- **What a real fix reaches.** The oracles pick the right box with GT. A
  real gate will snap some wrong boxes and miss some right ones.
- **Phases and denominators.** Three of twelve phases were replayed, and LK
  stride 8 uses all its eight phases.
