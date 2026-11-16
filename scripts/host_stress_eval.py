"""Host diagnosis (not a research result): run the evaluation that keeps failing on this host
(sdb.evaluate on the Goal 08 oracle pass-A tracker output, runs/goal08/ceiling_A) in a loop,
one worker pinned to each visible CPU (taskset), each evaluation in a fresh process, and
compare every result with results/goal08_ceiling_dev.csv exactly. Prints, per CPU, the count
of evaluations that were OK, MISMATCH, EXC (Python exception) or SIG (killed by a signal).

Usage: PYTHONPATH=. python scripts/host_stress_eval.py MINUTES [CPUS]   (CPUS e.g. 0-11)
       PYTHONPATH=. python scripts/host_stress_eval.py --one PHASE_DIR   (worker)
Note: WSL vCPU numbers need not map to fixed physical cores.
"""
import collections
import csv
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

CSV = Path("results/goal08_ceiling_dev.csv")
RUNS = Path("runs/goal08/ceiling_A")
DATA = Path("data/sportsmot/train")
KEYS = ["HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW"]


def expected():
    exp = collections.defaultdict(dict)
    for r in csv.DictReader(open(CSV)):
        exp[f"{r['schedule']}_p{r['phase']}"][r["seq"]] = r
    return exp


def one(phase_dir):
    from sdb.evaluate import evaluate
    exp = expected()[phase_dir]
    res = evaluate(DATA, RUNS / phase_dir, {q: int(r["frames"]) for q, r in exp.items()})
    bad = [q for q, r in exp.items()
           if any((repr(res[q][k]) if isinstance(res[q][k], float) else str(res[q][k])) != r[k]
                  for k in KEYS)]
    print("MISMATCH " + ",".join(bad) if bad else "OK")


def cpus(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def main(minutes, cpu_list):
    phases = sorted(expected())
    assert len(phases) == 24
    stats = collections.defaultdict(collections.Counter)
    lock = threading.Lock()
    stop = time.time() + 60 * minutes
    py = [sys.executable, "-X", "faulthandler", __file__, "--one"]
    log = open("runs/goal08/host_stress.log", "a")

    def loop(cpu):
        i = cpu
        while time.time() < stop:
            ph = phases[i % len(phases)]
            i += 1
            p = subprocess.run(["taskset", "-c", str(cpu), *py, ph], capture_output=True, text=True)
            last = (p.stdout.strip().splitlines() or [""])[-1]
            if p.returncode < 0 or p.returncode > 128:
                kind = "SIG"
            elif p.returncode != 0:
                kind = "EXC"
            else:
                kind = "OK" if last == "OK" else "MISMATCH"
            with lock:
                stats[cpu][kind] += 1
                if kind != "OK":
                    tail = " | ".join(p.stderr.strip().splitlines()[-3:])
                    log.write(f"{time.strftime('%H:%M:%S')} cpu{cpu} {ph} {kind} rc={p.returncode} {last} {tail}\n")
                    log.flush()

    ts = [threading.Thread(target=loop, args=(c,)) for c in cpu_list]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    total = collections.Counter()
    for c in cpu_list:
        total.update(stats[c])
        print(f"cpu{c}: " + " ".join(f"{k}={stats[c][k]}" for k in ("OK", "MISMATCH", "EXC", "SIG")))
    print("total: " + " ".join(f"{k}={total[k]}" for k in ("OK", "MISMATCH", "EXC", "SIG")))


if __name__ == "__main__":
    if sys.argv[1] == "--one":
        one(sys.argv[2])
    else:
        main(float(sys.argv[1]), cpus(sys.argv[2] if len(sys.argv) > 2 else f"0-{os.cpu_count() - 1}"))
