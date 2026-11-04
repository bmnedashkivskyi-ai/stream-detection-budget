# stream-detection-budget: instructions for sessions

Dogfood 3 (M8) of the research-orchestrator plugin (decision:
/mnt/e/hobby/research-orchestrator/docs/decisions/0026-dogfood-3-target-stream-detection.md;
kickoff: /mnt/e/hobby/research-orchestrator/docs/m8-kickoff-prompt.md).

Area: how often a video stream needs the expensive detector when a cheap
tracker carries objects between detections.

## Rules

- The research discipline is the subset of practices the human selected
  (the selection `Ruling` in `research/LEDGER.md`). Do not invoke a
  skipped practice; follow a minimal one as its playbook page says
  (/home/consul/prjs/research-methodology/playbook/).
- Every design decision the human makes is a `Ruling` in the Ledger.
- Keep `research/process-log.md`: dispatches by role, review rounds, lost
  compute, and where a skipped practice would have caught something.
- Large data, model weights and raw outputs stay out of git (`.gitignore`);
  their location and checksums are recorded in a tracked file.
- GPU: RTX 4070 Ti, 12 GB; 12 CPU threads, 52 GB RAM (WSL2). Long runs
  follow research-orchestrator:long-job.

## Read-only

- /mnt/e/hobby/research-orchestrator, /home/consul/prjs/research-methodology,
  /home/consul/autoresearch, /home/consul/prjs/tabular-segmentation-cohesion,
  ~/research/ (background drafts).

Nothing is pushed.
