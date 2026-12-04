# arXiv submission metadata

Upload: `paper/arxiv/stream-detection-budget-arxiv.tar.gz` (built by `paper/build_arxiv.sh`; pdfLaTeX; `main.tex`, `main.bbl`, `fig1_g0045_hota.csv`).

- Title: Detector Calls and Box Carriers in Video Multi-Object Tracking: Fifteen Research Questions with Pre-committed Gates, Mostly Negative
- Authors: Bogdan Nedashkivskyi
- Primary category: cs.CV (Computer Vision and Pattern Recognition)
- Cross-list: cs.LG
- License: CC BY 4.0
- Comments: 14 pages, 1 figure, 6 tables. Code, gates, decision ledger and per-sequence results: https://github.com/bmnedashkivskyi-ai/stream-detection-budget
- Report number, journal reference, DOI: none
- MSC / ACM classes: none

## Abstract (plain text for the form, at most 1920 characters)

Run on every frame, a person detector dominates video tracking cost. We report fifteen research questions on two levers against it: calling the expensive detector only when needed, and carrying boxes between calls better than a point tracker. Each gate was committed to git before its candidate arm ran on the gate data, settings were tuned only on dev splits, and each gate was evaluated once and recomputed blind. Nine questions reached a gate, eight on held-out data. The detector is an unfiltered COCO-person Faster R-CNN; on SportsMOT gated arms have MOTA near -150. None of six trigger rules tried passed: five missed their development bars, and a learned call policy at 1 call in 12 frames (best of 2 attempts after 7) did not show non-inferiority within 1 HOTA point to stride 8 on DanceTrack val, nor an advantage over stride 12. A carrier that re-anchors Lucas-Kanade (LK) tracks to a cheap detector on every non-call frame (D10), at stride 12, was not worse than LK at stride 8 by more than one HOTA point with about two thirds of the expensive calls, on SportsMOT val (MOTA and DetA lower) and on DanceTrack train2 (single pre-fixed runs; on train2 the comparator was chosen after the stride-4 result below), but it runs the cheap detector on almost every frame. On DanceTrack val (third use, single pre-fixed run) it did not show a higher HOTA than LK at stride 4 while spending 13.96 vs 10.09 ms/frame of cached detector time, and timed end to end on DanceTrack train2 frames (one process, serial stages, batch 1, one phase, one run, one RTX 4070 Ti under WSL2, default detector settings) it did not show less time per frame than LK at stride 8. The one robust gain from changing LK itself: a background-motion mask improved HOTA, MOTA and identity switches of plain LK at equal calls (stride 12) on SportsMOT val (second use; best of 2 development attempts).
