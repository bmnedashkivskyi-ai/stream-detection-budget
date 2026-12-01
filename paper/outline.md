# Outline (Phase 2, for approval)

Working title: **Detector Calls and Box Carriers in Video Multi-Object Tracking: Thirteen Pre-registered Tests, Mostly Negative**

Type: empirical technical report (IMRaD), arXiv cs.CV. About 5,500 words, 3 tables, 2 figures.
Evidence: only gate `[result]` values, Ledger entries and the claim-audited summaries/outcome notes
of this repository; dev numbers always marked exploratory.

| § | Section | Content | Words | Evidence |
|---|---|---|---|---|
| — | Abstract (EN + UK) | Question, design (pre-registered gates, blind recompute, dev/gate split), main findings (no trigger beat a fixed stride; D10 non-inferior to LK stride 8 with ~⅔ calls but more detector time; no gain at equal time on DanceTrack), scope | 250 | summaries |
| 1 | Introduction | Cost of per-frame detection; two levers: *when* to call (schedules, [luo2019dort]) and *how to carry* boxes between calls (flow/propagation [zhu2017dff], LK [lucas1981iterative]); why negative results with pre-registration matter; contributions (4 bullets) | 600 | — |
| 2 | Related work | Adaptive detect-or-track scheduling; keyframe propagation; tracking-by-detection benchmarks and metrics (MOTChallenge, DanceTrack, SportsMOT; HOTA, CLEAR MOT, IDF1) | 500 | refs |
| 3 | Experimental protocol | 3.1 Setup: detectors (Faster R-CNN R50-FPN v2, MobileNetV3-Large-FPN), LK carrier, TrackEval; strides and phase averaging. 3.2 Discipline: Goals/directions, gates committed before data, dev-only iteration with budgets, one-shot gate evaluation, blind recompute, results critique and claim audit, spent-data rule, duplicate runs (A == B). 3.3 Data use (dev vs gate splits, uses per split). 3.4 Cost accounting (cached detector timings; what is not counted) | 1,100 | Ledger Rulings, gate files, data_manifest |
| 4 | Results | 4.1 Call schedules (Goals 01–05): table of dev bests (exploratory), G-0015 failed. 4.2 Carriers vs LK stride 8 (Goals 06–08): G-0017, G-0018/19 passed (critic's wording), D11–D13 negative on dev. 4.3 Improving the carrier (Goals 09–11): G-0029..31 passed (mask helps LK), G-0032 failed (no HOTA difference inside D10), G-0038..40 passed inside noise. 4.4 Cost (Goals 12–13): sparse light detector fails quality on dev; at about equal dev detector time D10 loses HOTA to LK stride 4 on DanceTrack val (G-0045 failed, G-0046 passed), detector time 13.959 vs 10.086 ms | 1,500 | gate [result], outcome notes, critique outputs |
| 5 | Discussion | What the line of work shows and does not; where the protocol changed conclusions (critiques that narrowed 6 of 7 gate sets; final reviews catching a timing-unit error); noise at 7–25 sequences; spent data | 800 | Ledger critique Rulings, retro input |
| 6 | Limitations | One detector family; COCO-person detector unfiltered; cached timings, CPU not counted; dev split reuse; small gate sets; agent-assisted execution | 350 | — |
| 7 | Conclusion | 3–4 sentences | 150 | — |
| — | Declarations | Data availability (repo, data not redistributed; download sources), ethics (public datasets, no new human-subject data), CRediT, COI none, funding none, AI-use statement | 300 | — |

Table 1: Goals, directions, gate data, gates and verdicts (13 rows).
Table 2: Gated values with blind recompute agreement (15 gates).
Table 3: Goal 13 metrics D10 − LK stride 4 with CIs.
Figure 1: protocol flow (Goal → design → gates → dev iteration → pin → one-shot gate → critique → audit).
Figure 2: per-sequence HOTA differences for G-0045 (from results/d19_val_*.csv).
