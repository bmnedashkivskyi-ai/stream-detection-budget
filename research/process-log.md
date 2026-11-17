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
| 2026-11-05 | final reviewer (opus) | whole branch abd467b..303ea4d | With fixes: 2 Important (multi-CSV proxy always -1e9; no validity check), fix wave d592b7a, re-review (sonnet) clean |
| 2026-11-05 | claim auditor (sonnet, practice 10) | D1 outcome note, whole artifact | blocking: 1 unsupported Ledger citation (closure not yet recorded) |
| 2026-11-05 | claim auditor (sonnet, practice 10) | scoped re-audit (diff only) | clear |
| 2026-11-05 | builder check (general-purpose, practice 1) | read Design Note draft of direction 1 | 5 questions: 4 settled as orchestrator calls, 1 to the owner (stride phase) |
| 2026-11-05 | builder check (general-purpose, practice 1) | read Design Note draft of D2 (Goal 02) | 3 questions, all settled as orchestrator calls under delegation (OC-013..OC-015), none to the owner |
| 2026-11-05 | claim auditors ×2 (sonnet, practice 10) | Goal 02 note; D2 Design Note (whole artifacts) | both clear; cleared the pending claim-audit after Goal 01 closure |
| 2026-11-05 | implementer T1 (sonnet) + reviewer (sonnet) + re-review (haiku) | D2 Kalman tracker | 1 Important (drop-after-3-misses test vacuous), fixed in 1 round |
| 2026-11-05 | implementer T2 (sonnet) | D2 appearance embedder | DONE; report first lacked TDD evidence and misstated the weights as pre-cached (corrected on request) |
| 2026-11-05 | implementer T3 (sonnet) + reviewer (sonnet) | D2 runner, calibration, attempt script | clean (5 minors deferred) |
| 2026-11-05 | final reviewer (opus) + fix (sonnet) + re-review (sonnet) | D2 code branch | With fixes: 1 Critical (A/B script did not stop on mismatch, also in D1), 2 Important; one fix wave, all addressed |
| 2026-11-05 | claim auditor (sonnet, practice 10) ×2 | D2 outcome note: whole, then scoped re-audit | blocking (4 TOO BROAD), then clear |
| 2026-11-05 | builder check (sonnet, practice 1) | D3 Design Note | nothing important left |
| 2026-11-05 | implementer T1 (sonnet) + reviewer (sonnet) | D3 LK signal hook, AppSignal, rule, attempt script | clean (3 minors deferred) |
| 2026-11-05 | final reviewer (opus) + fix (sonnet) + re-review (sonnet) | D3 code branch | With fixes: 1 Important (embedder attached to every/stride16 jobs with a D3 config, ~17× val work), 4 minors; one fix wave, all addressed |
| 2026-11-06 | builder check (sonnet) | D5 Design Note | 3 questions, settled as OC-044..OC-046 |
| 2026-11-06 | claim auditor (sonnet) ×2 | Goal 04 note: whole, then scoped re-audit | blocking (1 ORPHAN: my "25%"), then clear |
| 2026-11-06 | implementer T1 (sonnet) + reviewer (opus) + fix round (same implementer) | D5 budget-12 trigger, stride8/12, G-0013, proxy-s8, scripts | Approved, 7 Minor (5 fixed in 7cabf37); TDD order slip again (code before tests, RED by stash) |
| 2026-11-06 | final reviewer (opus) | D5 code branch | Ready; 5 Minor (docstring, dead constant fixed; G-0013 stricter reading in Ledger; design-note wording fixed; 1 parked) |
| 2026-11-06 | claim auditor (sonnet) ×2 | D5 outcome note: whole, then scoped re-audit | blocking (1 TOO BROAD: my noise comparison, also in the owner's option text), then clear |
| 2026-11-06 | claim auditor (sonnet) | Summary of Goals 01–04 | clear (2 advisory wording notes) |
| 2026-11-06 | builder check (sonnet) | D6 Design Note | 5 questions; 1 spec defect (unconditional θ would fire at the first allowed frame), fixed before code; all settled OC-055..OC-058 |
| 2026-11-06 | implementer T1 (sonnet) + reviewer (opus) + fix round | D6 track_ids, features, label, logger | Approved, 5 Minor (3 fixed in 389a807) |
| 2026-11-06 | implementer T2 (sonnet) + reviewer/final (opus) + 2 fix rounds | D6 training, PolicyTrigger, windowed_policy, G-0014, script | implementer found my θ spec defect (empty row set; OC-059); review: 1 Important (no code guard against dev sequences in training) fixed in f35f084 |
| 2026-11-06 | claim auditor (sonnet) ×3 | D6 outcome note: whole, then 2 scoped re-audits | blocking (1 ORPHAN: unlabelled exploratory gap count), blocking (TOO BROAD: unmeasured window mechanism in the rewritten sentence), then clear |
| 2026-11-06 | builder check (sonnet) | D7 Design Note | 6 questions; 1 spec defect (label's second term constant within a segment), fixed before code with a frame-matched counterfactual; settled OC-067..OC-071 |
| 2026-11-06 | implementer T1 (sonnet) + reviewer/final (opus) + fix round | D7 gain logger, --theta-all, G-0015, scripts | label and row selection confirmed; 2 Important (D6 report key order changed; training script could skip A/B after a crash) fixed in 90c785a |
| 2026-11-06 | blind recompute (sonnet) + results critic (opus) | G-0015 | blind value equal to full precision; critique blocking (claims): non-inferiority not shown but inferiority beyond the margin not shown either; best of 2 after 7; no evidence over stride 12 |
| 2026-11-07 | claim auditor (sonnet) ×2 | D7 outcome note: whole, then scoped re-audit | blocking (TOO BROAD: val cache identity without a cited record), then clear |
| 2026-11-07 | claim auditor (sonnet) | Summary of Goal 05 | clear (1 advisory citation note) |
| 2026-11-07 | builder check (sonnet) | D8 Design Note | 5 questions (flow cache determinism, pin order, RAFT stride-8 rows, dev set, scale-1.0 cost); settled OC-077..OC-080 |
| 2026-11-07 | implementer T1 (sonnet) + reviewer/final (opus) + fix round | D8 flow cache, dense box step, runner, G-0016, scripts | Approved / Ready with fixes; 7 Minor fixed in e99eac2 (incl. a cache-wiping rm -rf in d8_flow.sh and a test passing for the wrong reason) |
| 2026-11-09 | claim auditors ×2 (sonnet, practice 10) | D8 outcome note: whole, then scoped re-audit | blocking (2 findings), then clear |
| 2026-11-09 | builder check (sonnet) | D9 Design Note | 6 questions (phases vs light cache, cache determinism, proxy base, unconfirmed tracks, compute report, other light models); settled OC-084..OC-088, 2 answered by design/code |
| 2026-11-09 | implementer T1 (sonnet) + reviewer/final (opus) + fix round + re-review (sonnet) | D9 light cache option, snap step, runner, G-0017 mode, scripts | Approved; 4 Minor fixed in 7f4a8a9 (light cache sha in meta, effective test for snapping unconfirmed tracks, --deterministic for OC-084, file close) |
| 2026-11-09 | blind recompute (sonnet) | G-0017 | equal to full precision (−0.9691300907283805) |
| 2026-11-09 | results critic (opus) | G-0017 | blocking (claims): margin 0.03 inside noise, MOTA/IDSW worse, compute differs; owner accepted the critic's wording |
| 2026-11-10 | claim auditors ×2 (sonnet) | D9 outcome note: whole, then scoped | blocking (2 unlabelled dev timings, 1 loose decomposition), then clear |
| 2026-11-10 | builder check (sonnet) | D10 Design Note | 6 questions; 2 to the owner (identity bar, pin rule), 4 settled OC-089..OC-092 |
| 2026-11-10 | implementer T1 (sonnet) + reviewer/final (opus) + fix round + re-review (sonnet) | D10 amb_iou veto, proxy-d10, G-0018/G-0019 modes, scripts | Approved; 6 Minor fixed in cd1373a (val pin guard in d10_caches.sh, config sha and clean tree in d10_val.sh, env overrides visible, d9ref tied to base). The implementer's dry run wrote 5-frame junk caches into runs/dets/sportsmot_train(_check) and deleted them. |
| 2026-11-12 | none (orchestrator inline, TDD) + reviewer (opus) | resumable evaluation: run_schedules --resume, d10_val.sh D10_RESUME=1 (Ruling 2026-11-12) | 0 Critical; 1 Important (no fsync: after a host crash a job marker could vouch for an empty tracker file; A == B would catch it) fixed with tests: tracker sha256 in job markers and evaluations, fsync, unreadable state treated as absent; Minor fixed: GT/seqinfo/frame list and untracked code in the fingerprint, fingerprint removed first on a fresh start, log tail on failure in d10_val.sh; Minor accepted: venv not fingerprinted, flow cache by path (raft only), a hard worker death hangs mp.Pool (as before) |
| 2026-11-12/13 | implementer T1 (opus) + task reviewer (opus) + fix round + re-review (sonnet) + final review (opus) | Goal 07 dir 2 selection: snap_hook, event/oracle library, runners | Approved; 1 fix round (H3vlow class, one meaning of "taken"); final review: ready to merge, 1 Important deferred to D11 (duplicated snap block) |
| 2026-11-13 | claim auditors ×3 (sonnet) | selection note: whole, then 2 scoped | blocking (6 ORPHAN as labelled/rounded, 9 TOO BROAD, incl. the DetA conclusion), blocking (2), clear |
| 2026-11-13 | builder check (practice 1) | D11 Design Note | 6 questions, all settled as orchestrator calls OC-095..OC-100 |
| 2026-11-13 | implementer T1 (opus) + task reviewer (opus) | D11 re-acquisition step, config keys, proxy-d11/G-0020..22 modes, scripts (5367ae9) | Approved; 7 minors deferred (one: hook detail out of step with D11, so the goal07 event classifier is not used on D11 attempts) |
| 2026-11-13 | claim auditors ×2 (sonnet) | D11 outcome note: whole, then scoped | blocking (4 ORPHAN, labels only; values verified), clear |
| 2026-11-14 | claim auditors ×2 (sonnet) | Goal 07 note after Goal-closed: whole, then scoped | clear (one stale D11 status line noted, fixed), clear |
| 2026-11-14 | final reviewer (opus) | d11-reacquire whole branch 25357ef..19023c6 (code part) | Ready to merge: Yes; 0 Critical, 0 Important, 4 Minor: eligible-population wording of d11_reacq_reasons.py fixed in the docstring and iteration log (counted only frames with a light box; conservative), d11_attempt_diag.py made cwd-independent; proxy_d11 duplication and an unremoved temp dir accepted |
| 2026-11-14 | claim auditors ×2 (sonnet) | Goal 08 note before its first commit: whole, then scoped | blocking (1 TOO BROAD: D8 subset restriction dropped), clear |

## Review rounds

| Date | Text / gate | Reviewer | Round | Blocking findings |
|---|---|---|---|---|
| 2026-11-05 | D1 outcome note | claim audit | 1 (whole) | Ledger citation to a closure entry that did not exist yet |
| 2026-11-05 | D1 outcome note | claim audit | 2 (scoped re-audit) | none |
| 2026-11-05 | Design Note direction 1 | builder check | 1 | stride phase luck (owner Ruling); τ degenerate at 1.0 (fallback pre-specified) |
| 2026-11-05 | Design Note D2 | builder check | 1 | weak-filter stop undefined; GPU determinism fallback; covariance factor shared across tracks |

| 2026-11-05 | D2 outcome note | claim audit | 1 (whole) | 4 TOO BROAD: duplicate runs overstated; untested aspect-gain and no-defect explanations; carrier not isolated |
| 2026-11-05 | D2 outcome note | claim audit | 2 (scoped re-audit) | none |

| 2026-11-05 | D3 outcome note | claim audit | 1 (whole) | 2 TOO BROAD ("four of five" where the file shows all five; schedule closeness not measured), 2 minors |
| 2026-11-05 | D3 outcome note | claim audit | 2 (scoped) | 1 TOO BROAD in the fix (attempt 06 also changed C_max) |
| 2026-11-05 | D3 outcome note | claim audit | 3 (scoped) | none |

| 2026-11-05 | D4 Design Note | builder check | 1 | catch-up would burst on consecutive frames (spec defect, fixed before code); 5 more questions settled as orchestrator calls |
| 2026-11-05 | D4 code branch | task review (sonnet), final review (opus) | 1 + 1 fix wave | 1 Important: W not a multiple of 16 accepted (would under-spend vs stride 16); fixed before attempt 01 |
| 2026-11-05 | D4 outcome note | claim audit | 1 (whole) | none |
| 2026-11-06 | D5 Design Note | builder check (sonnet) | 1 | val download/cost, attempt base, gate_stats wiring; all settled as orchestrator calls OC-044..OC-046 |
| 2026-11-06 | Goal 04 note | claim audit (sonnet) | 1 (whole) + scoped re-audit | 1 ORPHAN: my "25% fewer" (1/12 vs 1/8 is a third fewer); the wrong figure had been in the owner's option text, owner re-confirmed 1/12; 1 minor TOO BROAD |
| 2026-11-09 | D8 outcome note | claim audit | 1 (whole) + 2 (scoped) | 1 ORPHAN ("within 0.1" was 0.103), 1 wording (CI gap called a mean); re-audit clear |
| 2026-11-12 | resume change (sdb/run_schedules.py, scripts/d10_val.sh) | code review (opus) | 1 | none Critical; 1 Important (marker without fsync after a host crash), fixed before the val run |
| 2026-11-16 | D12 Design Note | builder check (sonnet) | 1 | nothing important left; three design calls logged as OC-104..OC-106 |
| 2026-11-16 | D12 code branch (d12-gated-velocity) | task review (sonnet), final review (opus), scoped re-review (sonnet) | 1 + 1 fix wave | task review clean (4 Minor); final review 0 Critical/Important, caught a 1–3-frame first velocity span in phases ≥ 1 (fixed before any run, OC-107) and val not bound to the pinned code (OC-108); re-review clear, 2 Minor parked |
| 2026-11-16 | D12 outcome note | claim audit (sonnet) | 1 (whole) + 2 (scoped) | 3 TOO BROAD in the grounding paragraph (0.962 without the moved-interval filter; ICC named "under-following"; confidence-bin range 25–33% for 24.9–33.1%), fixed; re-audit 2 clear |
| 2026-11-16 | D13 code branch (d13-background-masked-lk) | task review (sonnet), final review (opus), scoped re-review (sonnet) | 1 + 1 fix wave | task review clean (5 Minor); final review 0 Critical, 2 Important: masked_steps counted all-foreground steps (24.5% on one sequence; dropped_steps added) and d13_attempt.sh did not refuse a dirty sdb/ (guard added); re-review clear, 2 Minor parked. TDD order kept this time (RED first). |

## Lost compute

| Date | Job | Wall time lost | Cause |
|---|---|---|---|
| 2026-11-05 | D1 dev base run, re-run with faulthandler | 5 min 9 s CPU-only | second SIGSEGV, faulthandler: numpy allocation (np.ones) inside TrackEval preprocessing at phase 5. H2 test (34 sequential evals, no pool) once raised an exception in hota.py:92, once passed 34/34: non-deterministic failures of deterministic code, i9-14900K. Owner Ruling: duplicate runs, ≤ 4 workers. |
| 2026-11-05 | D1 dev base run (every + 16-phase stride16, 5 seqs) | 5 min 47 s CPU-only (8 workers) | parent python killed by SIGSEGV (kernel: general protection fault in python3.12) during TrackEval of phase 15; not reproducible (phase 15 evaluated alone 3/3 ok); treated as a host event; partial output not used, re-run with -X faulthandler. Caught by the long-job done criterion (exit status + row count): /usr/bin/time's later "Exit status: 0" line was misleading, its first line said signal 11. |

| 2026-11-05 | D2 code branch c362f1d..5a5f925 | final review (opus) | 1 | 1 Critical: scripts/d1_attempt.sh and d2_attempt.sh used `cmp A B && echo` under `set -e`, which does not stop on A != B; D1 acceptance re-checked by the orchestrator with cmp on all three attempts: identical, so no D1 number is affected |
| 2026-11-07 | D8 train1 flow cache, pass A (scripts/d8_flow.sh) | about 20 min GPU (19 of 20 sequences written, last file 12:23; estimate from the log's ms per pair) | process ended while writing dancetrack0049 (a .tmp.npy left, no exit line in the log, pass B never started); the session ended with it, cause not recorded. Partial cache not used: whole job re-run 2026-11-09 (A, B, compare). |
| 2026-11-10 | D10 d9ref_A (scripts/d10_base.sh, light stride12, D9 config) | about 12 min CPU (phase 0 done, phase 1 partway; log ends 16:58) | the process ended with the session; no exit line; the host was up again at 2026-11-11 09:32, cause not recorded. LK base A and B had finished and A == B was re-checked on 2026-11-11. Partial d9ref output not used: the d9ref part re-run with D10_RESUME=d9ref (A and B). |
| 2026-11-11 | D10 attempt 01, pass A (scripts/d10_attempt.sh 01) | 1 h 41 min 48 s CPU (all 12 phases tracked; evaluation died at phase 2) | SIGSEGV (exit 139), faulthandler: TrackEval clear.py:100 (numpy fancy-index add `gt_id_count[gt_ids_t] += 1`) inside sdb.evaluate. Phase 2 re-evaluated alone on a copy of the same tracker files 3/3 ok with identical output: not reproducible, treated as a host event as in D1 (i9-14900K). No CSV written; partial output not used; the whole attempt re-run (A and B). |
| 2026-11-11 | D10 attempt 01 re-run, pass B | about 1 h 40 min CPU (tracking done; evaluation died after phase 4) | SIGSEGV (exit 139), faulthandler: TrackEval mot_challenge_2d_box.py:239 (_load_raw_file), a different site from the morning crash: host event. Pass A of this re-run finished (540 rows, meta checks passed) and is kept (OC-094); only pass B re-run with D10_RESUME=B. |
| 2026-11-12 | D10 val run (scripts/d10_val.sh), candidate pass B | about 25 min CPU (127 of 540 tracking jobs done) | Python ValueError in a worker inside sdb/track.py:97 flow_box (`np.median(db[valid] / da[valid])`: "input operand has more dimensions than allowed by the axis remapping", on 1-D arrays); pass A had run every job of the same input without error: a non-deterministic failure of deterministic code, host (as D1's hota.py exception). Resumed with D10_RESUME=1 (Ruling 2026-11-12): the 127 stored jobs kept, A == B still decides. |
| 2026-11-13 | D11 attempt 01, pass A (scripts/d11_attempt.sh 01) | the in-flight jobs only, at most 4 jobs (474 of 540 tracking jobs stored; crash 09:32, start 08:02) | Python ValueError in a worker, sdb/track.py:93 flow_box → numpy triu_indices: "input operand has more dimensions than allowed by the axis remapping", the same message as on 2026-11-12; flow_box is LK code unchanged by D11. Treated as a host event; resumed with D11_RESUME=1 (474 stored jobs kept; A == B still decides; a repeat on the same job would point to the code instead). |
| 2026-11-13 | D11 attempt 01 resumed, pass B | about 1 min (all 540 tracking jobs and 4 of 12 phase evaluations stored; evaluation of the fifth phase died, log ends 11:29) | SIGSEGV in the run_schedules parent during TrackEval, after "evaluated stride12 p3" (faulthandler printed no Python frame): host event as on 2026-11-11. Pass A had finished (540 rows) after the morning resume. Resumed again with D11_RESUME=1: the stored jobs and evaluations kept, A == B still decides. |
| 2026-11-13 | D11 attempt 02, pass A (scripts/d11_attempt.sh 02) | the in-flight jobs only, at most 4 jobs (239 of 540 tracking jobs stored; crash 14:59) | the same ValueError at the same site (sdb/track.py:93, `np.triu_indices(len(a), 1)` on an int; the third time in two days, each time on a job other runs had completed); host event; resumed with D11_RESUME=1. |
| 2026-11-15 | Goal 08 grounding oracle, pass A (scripts/goal08_ceiling.sh) | 4 min 3 s CPU (no resume in this script; whole job re-run) | the same ValueError message ("input operand has more dimensions than allowed by the axis remapping"), now inside sdb/track.py:56 iou_matrix called from the oracle: the fourth occurrence in three days, at a third numpy site; host event. |
| 2026-11-15 | Goal 08 grounding oracle re-run, pass B (scripts/goal08_ceiling.sh) | about 5 min CPU (pass A finished, 1080 rows, 01:19; pass B tracked all 24 runs, evaluation stopped after "evaluated full p8", log ends 01:24) | process ended with the session; no traceback, no exit line, cause not recorded. Partial B not used; whole script re-run 2026-11-16 (no resume in this script). |
| 2026-11-16 | Goal 08 grounding oracle second re-run, pass B (scripts/goal08_ceiling.sh) | about 6 min CPU (pass A finished 00:41, 1080 rows; B died 00:47 during evaluation; whole run 14 min 08 s) | the same ValueError message again, now in TrackEval clear.py:97 (`np.sum(is_idsw)`): the fifth occurrence in four days, at a fourth numpy site, always this one message; host event. Pass A kept, only B re-run (OC-102, GOAL08_RESUME=B). |
| 2026-11-16 | Goal 08 grounding oracle, pass B only (GOAL08_RESUME=B) | 4 min 06 s CPU (all 24 runs tracked, identical to A by diff -r; died in the first evaluation) | SIGSEGV (exit 139), faulthandler: TrackEval clear.py:105 eval_sequence; dmesg: "potentially unexpected fatal signal 11" on CPU 7. Third consecutive failure of this job; host event. B re-run once more. |
| 2026-11-16 | Goal 08 grounding oracle, pass B only, second try | 4 min 33 s CPU | the same ValueError message again during evaluation; fourth consecutive failure of this job (sixth occurrence of the message in four days). Re-runs stopped; host question handed to the owner. |
| 2026-11-17 | D13 attempt 02, pass B (scripts/d13_attempt.sh 02, `taskset -c 0-6,8-11`) | the in-flight jobs only, at most 4 (333 of 540 tracking jobs stored; pass A finished) | the same ValueError message ("input operand has more dimensions than allowed by the axis remapping") in a worker, sdb/track.py _move_box `np.median(db[valid] / da[valid])` (flow_box arithmetic, unchanged code), with WSL vCPU 7 excluded: the vCPU-7 hypothesis (OC-103) no longer explains the failures. Host event; resumed with D13_RESUME=1 (stored jobs kept, A == B decides). |
| 2026-11-17 | D13 attempt 02, pass B resumed | the phase evaluation in flight (all 540 tracking jobs and 7 of 12 evaluations stored; 41 min 53 s run) | the same ValueError inside TrackEval during evaluation ("Tracker  was unable to be evaluated"), pinned off vCPU 7; host event; resumed again with D13_RESUME=1. |

## Where a skipped practice would have caught something

Skipped: 6 (parallel variants). Minimal: 7.

| Date | Practice | What happened |
|---|---|---|
| 2026-11-05 | 6 (skipped) | Bit: after attempt 3 the only remaining moves were threshold tuning (τ, φ, min_gap) chosen by dev result; the skip condition forced a stop-or-adopt decision, and the owner closed D1. Practice 6 was not needed to catch an error, but its skip condition bounded the search. |
| 2026-11-05 | 7 (minimal) | Reading real signatures before the smoke run found nothing wrong; the plan's own arithmetic (expected call count) was wrong and was caught by the implementer's test, not by practice 7. |

## Notes

- 2026-11-05: practice 7 (minimal) applied: read the real signatures of fasterrcnn_resnet50_fpn_v2, the COCO_V1 weight meta (person = label 1), decode_jpeg and calcOpticalFlowPyrLK before the smoke run. TrackEval 12c8791 needs the removed numpy aliases; restored in our wrapper.
- 2026-11-05: owner's "5%" margin over stride was held after a reading that stride 2 may sit near every-frame HOTA; a baseline-only curve on 5 train sequences (practice 1 / 3) runs before the gate is fixed.

- 2026-11-05: practice selection recorded (LEDGER Ruling, same date).

- 2026-11-05: D1 closed negative on the dev proxy after 3 of 10 attempts; 0 gates evaluated; val unspent. GPU used so far: about 9 min (two train-detection passes of ~4.5 min); CPU dominated (tracking + TrackEval).
- 2026-11-05: host BIOS updated on the owner's side (Gigabyte Z790 AORUS ELITE AX ICE, BIOS F10 dated 2026-09-29; Windows reports CPU microcode revision 0x137; WSL shows 0xffffffff). This explains the WSL restart at about 14:52; no job was running (last commit 12:50, no files written after it). The microcode limits further Raptor Lake degradation but does not undo any that already happened, so the duplicate-run Ruling (2026-11-05) stands until the owner changes it.
- 2026-11-05: D2 closed before any attempt: the pre-registered stop OC-013 (an orchestrator call under delegation) fired on the Kalman baselines; a single diagnosis (owner Ruling) then led the owner to change Goal 02's carrier to LK. Compute: about 2 min for the duplicated baselines, a few minutes for the diagnosis; GPU only for the determinism checks and the smoke run. Practice 7 (minimal) did not catch the aspect-noise effect: the ByteTrack values were copied as specified, and the stop rule, not a read of the code, caught the weak tracker.
- 2026-11-05: D3 closed by the owner after 7 of 10 dev attempts (none met the proxy; val unspent). Each attempt about 2 min 20 s wall (duplicate runs, 4 workers, GPU embedding); τ calibration twice per value. One own slip: a cleanup `sed -i '1d'` dropped a data line from research/diagnostics/d3_attempt01_diag_dev.txt; restored from the job output in the next commit.
- 2026-11-05: practice 6 (skipped) bit again: after attempt 01 the diagnosis pointed at threshold changes, which the D1 closure Ruling tied to practice 6; the owner allowed sequential single changes within N for D3 instead (Ledger Ruling "D3 attempts may change τ, φ or min_gap one at a time within N = 10").
- 2026-11-05: D4 closed by the owner after 6 of 10 dev attempts (best of 6: attempt 01, close to both bars; every single change around it scored lower). A pre-plan simulation of the windowed rule (counts only, no data) confirmed the per-sequence cap before any code; the D4 implementer drafted code before tests (TDD order deviation, RED shown afterwards by stashing).
- 2026-11-06: own slip: commit 22ec562 recorded only the Ledger entry although its message named the Goal 04 / D5 text fixes (the path-limited git add ran while the Task 1 implementer was working in the same tree); fixes committed later with the clear verdict.
- 2026-11-06: own slip: the D5 outcome note was committed (5874933) before its claim audit; the audit verdict and any fixes follow in later commits.
- 2026-11-06: D5 closed by the owner after 3 of 10 dev attempts (best of 3: an exploratory −1.23 against stride 8; none met the proxy; val unspent). Dev base about 21 min wall for A and B (4 workers); each attempt about 2 min 20 s plus a ~1.5 min diagnosis. GPU use small (embedding only).
- 2026-11-06: D6 closed after 7 of 10 dev attempts (best of 7: attempt 03, an exploratory −0.13 against stride 8; none met the proxy; val unspent). Compute: detection cache for 15 training sequences twice (~2 × 13 min GPU), training rows twice (~10 min each), on-policy rows twice (~12 min), each attempt ~2 min 20 s plus ~2 min diagnosis. The code changes for attempts 02 (running-quantile θ) and 07 (on-policy logging, multi-rows training) were written by the orchestrator inline, tests first, without a subagent task review; no gate depends on them.
- 2026-11-06: own slip: in the first D6 outcome draft I wrote "20" gaps of ≥ 24 frames for attempt 01 (a shell sum that added the threshold, not the counts); caught by my own recount before the audit (true value 11).
- 2026-11-07: D7 closed negative after G-0015 failed on val (first gate evaluated in the project; val used once). Compute: gain rows 2 × ~50 min (240 tracker runs with embedding per pass), 2 dev attempts, val download (4.2 GB), val detections twice (~2 × 15 min GPU), val schedules twice (~1 h 30 min each, 550 jobs per pass). GPU use for Goals 01–05 stays well under 10 GPU-hours.
- 2026-11-09: D8 closed by the owner after 3 of 10 dev attempts (best: attempt 02, an exploratory −2.62 CI lower; none met the proxy; val unspent). Compute: train1 flow cache A + B 38 min 42 s GPU (after a lost partial pass on 2026-11-07), attempts 11 min 34 s, 11 min 23 s and 6 min 36 s wall (A and B), carrier diagnosis ~1.5 min per config. The carrier-only diagnosis (GT boxes carried without detector or association) located the attempt-01 loss in centre drift before any tuning; practice 6 (skipped) bounded the search again: after attempt 03 the remaining moves were untargeted config changes.
- 2026-11-09: D8 outcome note: claim audit blocking on two sentences (a "within 0.1" that was 0.103; a CI-lower-bound gap called a mean), fixed, scoped re-audit clear. Own slip: two diagnostic figures were first computed with scratch scripts; moved to a tracked script before the audit so they could be reproduced.
- 2026-11-10: own slip: the D9 outcome note was committed (draft) before its claim audit, as in D5; the audit verdict and any fixes follow in later commits.
- 2026-11-10: D9 closed positive within scope: G-0017 passed on val (second evaluation on val) after 1 of 10 dev attempts; the critic found the 0.03 margin inside noise. Compute: light cache train1 10 min 38 s and val 12 min 25 s (A + B), dev attempt 56 min, val run 1 h 07 min (A + B); goal06 oracle analysis 10 min. GPU use for Goal 06 stays well under 10 GPU-hours.
- 2026-11-13: own slip again (as D5, D9): the D11 outcome note was committed (draft, fd12290) before its claim audit; the verdict and any fixes follow in later commits.
- 2026-11-16: host stress test (owner chose option 1 of 4 after four consecutive Goal 08 oracle failures): scripts/host_stress_eval.py, 20 min, one pinned worker per WSL vCPU (12 of 32 host threads), the failing evaluation on pass-A output: 891 OK, 0 MISMATCH, 1 EXC ("input operand has more dimensions than allowed by the axis remapping", TrackEval hota matching), on vCPU 7; the kernel-logged SIGSEGV of the same day was also on CPU 7. Output: research/diagnostics/host_stress_2026-11-16.txt. A Windows-side test covering every core (Intel Processor Diagnostic Tool or OCCT) is the owner's. Pass B re-run pinned off vCPU 7 (OC-103).
- 2026-11-16: Goal 08 grounding oracle done: pass B pinned off vCPU 7 (OC-103) finished, exit 0, 1080 rows, A == B (cmp and diff -r), 8 min 18 s; results/goal08_ceiling_dev.csv sha256 24847a7f53222b91070e9c8872c7af1a13d36c123996de8c71db744c86b11d55. Summary: research/diagnostics/goal08_ceiling_summary_dev.txt.
- 2026-11-16: D12 implementer wrote code before tests again (TDD order deviation, as D4; RED shown afterwards by stashing sdb/).
- 2026-11-16: own slip again (as D5, D9, D11): the D12 outcome note was committed (draft, 5482320) before its claim audit; the verdict and any fixes follow in later commits.
- 2026-11-16: D12 closed by the owner after 1 of 10 dev attempts (pin rule not met on any condition; below LK stride 12 on HOTA, MOTA, IDSW; val unspent). Compute: grounding diagnostics ~3 min CPU; attempt 01 3 h 32 min wall for A and B (4 workers, pinned off vCPU 7), no host failure. GPU: none.
- 2026-11-17: D13 closed by the owner after 2 of 10 dev attempts (pin rule: IDSW held, HOTA bounds and MOTA failed in both; best of 2: attempt 01; above LK stride 12 on HOTA, MOTA and IDSW; val unspent). Compute: grounding diagnostics ~5 min CPU; attempt 01 4 h 01 min wall for A and B, no host failure; attempt 02 about 4 h plus two pass-B resumes after host ValueErrors with vCPU 7 excluded. GPU: none. This time the outcome note was audited before its first commit.
- 2026-11-17: D14 Task 1 (gate modes, pin guard, val script): implementer TDD with RED shown; task review approved, three minors fixed inline by the controller, two parked.
