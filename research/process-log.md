# Process log — stream-detection-budget

Short log for practice 13: dispatches by role, review rounds, lost
compute, and where a skipped practice would have caught something.

## Dispatches by role

| Date | Role | Task | Outcome |
|---|---|---|---|
| 2026-11-05 | none (orchestrator inline) | env set-up, data download, baseline pipeline, smoke run | no subagents so far |

## Review rounds

| Date | Text / gate | Reviewer | Round | Blocking findings |
|---|---|---|---|---|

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
