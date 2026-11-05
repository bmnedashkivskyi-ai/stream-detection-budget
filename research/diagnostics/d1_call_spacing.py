# Diagnose attempt 1 on dev: call spacing and what fired each call. No HOTA computed.
import sys, numpy as np, cv2
from pathlib import Path
sys.path.insert(0, "/home/consul/prjs/stream-detection-budget")
from sdb.track import run_sequence
from sdb.trigger import load_trigger
cv2.setNumThreads(1)
seq = sys.argv[1]
files = sorted(Path(f"data/dancetrack/train1/{seq}/img1").glob("*.jpg"))
dets = dict(np.load(f"runs/dets/train1/{seq}.npz"))
trig = load_trigger(Path("configs/d1_attempt01.json"))
log = []
def sched(st):
    c0 = trig.credit
    n = len(st.track_confs)
    frac = (sum(c < trig.tau for c in st.track_confs) / n) if n else 1.0
    fire = trig(st)
    if fire:
        log.append((st.frame, "rule" if (frac >= trig.phi) else "full", n, frac))
    return fire
rows, calls = run_sequence(files, dets, sched)
fr = np.array([1] + [f for f, *_ in log])
gaps = np.diff(fr)
kinds = [k for _, k, *_ in log]
print(seq, "calls", calls, "rule", kinds.count("rule"), "full", kinds.count("full"),
      "gap min/median/max", gaps.min(), int(np.median(gaps)), gaps.max(),
      "gaps>=32:", int((gaps >= 32).sum()), "gaps<=4:", int((gaps <= 4).sum()))
