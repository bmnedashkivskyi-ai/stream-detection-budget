# Process log — stream-detection-budget

Short log for practice 13: dispatches by role, review rounds, lost
compute, and where a skipped practice would have caught something.

## Dispatches by role

| Date | Role | Task | Outcome |
|---|---|---|---|
| 2026-11-05 | none (orchestrator inline) | env set-up, data download, baseline pipeline, smoke run | no subagents so far |
| 2026-11-05 | implementer T1 (sonnet) | phased stride, wider FrameState | DONE_WITH_CONCERNS; 1 fix round |
| 2026-11-05 | task reviewer T1 (sonnet) + re-review (haiku) | spec+quality | 1 Important (misses==0 filter untested), fixed |
| 2026-11-05 | implementer T2 (sonnet) | budgeted trigger | DONE_WITH_CONCERNS: plan's expected call count wrong (75 vs 72), ruled plan defect |
| 2026-11-05 | task reviewer T2 (sonnet) | spec+quality | clean |
| 2026-11-05 | implementer T3 (sonnet) | runner, tau calibration, gate stats | DONE |
| 2026-11-05 | task reviewer T3 (sonnet) | spec+quality | clean |
| 2026-11-05 | final reviewer (opus) | whole branch abd467b..303ea4d | pending |
| 2026-11-05 | builder check (general-purpose, practice 1) | read Design Note draft of direction 1 | 5 questions: 4 settled as orchestrator calls, 1 to the owner (stride phase) |

## Review rounds

| Date | Text / gate | Reviewer | Round | Blocking findings |
|---|---|---|---|---|
| 2026-11-05 | Design Note direction 1 | builder check | 1 | stride phase luck (owner Ruling); τ degenerate at 1.0 (fallback pre-specified) |

## Lost compute

| Date | Job | Wall time lost | Cause |
|---|---|---|---|

## Where a skipped practice would have caught something

Skipped: 6 (parallel variants). Minimal: 7.

| Date | Practice | What happened |
|---|---|---|

## Notes

- 2026-11-05: practice 7 (minimal) applied: read the real signatures of fasterrcnn_resnet50_fpn_v2, the COCO_V1 weight meta (person = label 1), decode_jpeg and calcOpticalFlowPyrLK before the smoke run. TrackEval 12c8791 needs the removed numpy aliases; restored in our wrapper.
- 2026-11-05: owner's "5%" margin over stride was held after a reading that stride 2 may sit near every-frame HOTA; a baseline-only curve on 5 train sequences (practice 1 / 3) runs before the gate is fixed.

- 2026-11-05: practice selection recorded (LEDGER Ruling, same date).
