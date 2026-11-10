# Goal 06 — data kept for review

Date: 2026-11-10. The owner asked to keep the data for a possible review
("дані збережи для можливого ревіью").

## Tracked in git
| What | Path |
|---|---|
| Goal note | research/goal-06-stronger-carrier.md |
| D8 Design Note, iteration log, outcome note | research/designs/2026-11-07-raft-carrier{,.iterations,.outcome}.md |
| Direction 2 selection analysis | research/designs/2026-11-09-goal06-direction2-selection.md |
| D9 Design Note, iteration log, outcome note | research/designs/2026-11-09-light-detector-carrier{,.iterations,.outcome}.md |
| Gates | research/gates/G-0016.toml (committed, never evaluated), research/gates/G-0017.toml (passed) |
| G-0017 commands | research/gates/cmds/G-0017_recompute.txt, G-0017_blind.py, G-0017_blind.txt |
| Gate raw files | results/d9_val_gate.csv (+ .meta.json), results/d7_val_gate.csv (+ .meta.json) |
| Dev raw files | results/d8_dev_base.csv, results/d8_dev_attempt0{1,2,3}.csv, results/d9_dev_attempt01.csv, results/goal06_ceiling_dev.csv, results/goal06_every_dev.csv (each with .meta.json) |
| Critique and diagnostics | research/diagnostics/G-0017_critique.py and _output.txt, d9_timing.txt, d8_attempt0*_carrier_*_dev.txt, goal06_ceiling_summary_dev.txt |
| Scripts | scripts/d8_*.sh, scripts/d8_carrier_{diag,gain}.py, scripts/d9_{light,attempt,val}.sh, scripts/d9_timing.py, scripts/goal06_*.{py,sh} |
| Ledger entries | research/LEDGER.md, 2026-11-07 to 2026-11-10 (Goal 06, D8, D9, G-0016, G-0017) |
| Cache checksums | data_manifest/README.md ("RAFT-small flow carrier (D8)", "Light detector carrier (D9)") |

## Not in git (gitignored, kept on disk)
Archive `runs/archive/goal06_review_2026-11-10.tar.gz`: 848,879,431 bytes,
sha256 `38dacad034a19e47686a35960f38593eb896e0bf63b88a58ccbda094b57d83ae`,
5,892 entries. Contents (also left unpacked in place under runs/):
- light detector caches, A and B: runs/dets_light/{train1,train1_check,val,val_check} and logs;
- expensive detector caches: runs/dets/{train1,val};
- tracker outputs (MOT txt per sequence and phase) of the val gate run, A and B: runs/d9_val/{A,B};
- LK val baselines of G-0015/G-0017: runs/d7_val;
- dev runs: runs/d9_dev (attempt 01 A/B), runs/d8_dev (base and attempts 01–03, A/B), runs/goal06 (oracle and every-frame, A/B);
- job outputs: runs/d9_val.out, runs/d9_attempt01.out, runs/d9_light_train1.out, runs/goal06_ceiling.out, runs/d8_attempt0*.out, runs/d8_flow_train1.out.

Not kept: the RAFT flow caches of D8 (76 GB, deleted at the owner's request on
2026-11-09). They can be recomputed with `scripts/d8_flow.sh train1 <20 seqs>`
and checked against the checksums in data_manifest/README.md.

## Re-checking G-0017
- `.venv/bin/python -m sdb.gate_stats G-0017 results/d9_val_gate.csv results/d7_val_gate.csv`
  prints −0.9691300907283805.
- `.venv/bin/python research/gates/cmds/G-0017_blind.py` prints the same value.
- To recompute from scratch: `scripts/d9_light.sh val <25 seqs>`, then
  `scripts/d9_val.sh configs/d9_attempt01.json`.
- `python3 /mnt/e/hobby/research-orchestrator/scripts/gate_check.py check --recompute`
  re-runs the recorded commands.
