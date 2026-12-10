stride4_0032_40.txt: MOT rows of stride 4 on the first 40 frames of
dancetrack0032, produced by `sdb/track.py` at commit 10aa45b (loaded as a
separate module). Regenerate with `.venv/bin/python tests/golden/make_golden.py`.

d24_off.csv, d24_off.json: sdb.run_schedules output without --eval-frames (CSV bytes; run-dir sha256;
meta and fingerprint keys and their path/clock/commit-independent values; state file list) on the
conftest fixture (2 sequences, 40 frames, every + stride8, --det-score 0.6), made at commit 1aa650c
before --eval-frames existed. Regenerate only deliberately with `.venv/bin/python tests/golden/make_golden_d24.py`.
