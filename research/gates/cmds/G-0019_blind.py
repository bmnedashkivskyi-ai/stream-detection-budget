import csv
from collections import defaultdict
def load(path, sched, nph):
    d = defaultdict(dict); dup = False
    for r in csv.DictReader(open(path)):
        if r['schedule'] != sched: continue
        p = int(r['phase'])
        if p in d[r['seq']]: dup = True
        d[r['seq']].setdefault(p, []).append(float(r['IDSW'])) if False else None
        d[r['seq']][p] = float(r['IDSW']) if p not in d[r['seq']] else None
    return d, dup
def load2(path, sched):
    d = defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r['schedule'] == sched:
            d[r['seq']].append((int(r['phase']), float(r['IDSW'])))
    return d
def ok(d, n):
    return len(d) == 45 and all(sorted(p for p, _ in v) == list(range(n)) for v in d.values())
g = load2('results/d10_val_gate.csv', 'stride12')
l = load2('results/d10_val_lk.csv', 'stride8')
if not (ok(g, 12) and ok(l, 8) and set(g) == set(l)):
    val = 1000000000.0
else:
    diffs = [sum(x for _, x in g[s]) / 12 - sum(x for _, x in l[s]) / 8 for s in sorted(g)]
    val = sum(diffs) / 45
print(repr(float(val)))
