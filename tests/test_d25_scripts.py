"""Static and fixture checks of scripts/d25_dev.sh (dev light-threshold sweep) and scripts/d25_gate.sh (G-0056..G-0058
gate run) on PersonPath22. The scripts are never run on real data here: guards and passes run in temporary fixture
repositories with a fake .venv/bin/python (sdb.detect writes stand-in caches; sdb.run_schedules fails, or with
FAKERUN=1 writes a stand-in CSV, run dir and meta through the real interpreter; sdb.rescore copies the CSV and
writes a rescore meta)."""
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "scripts/d25_dev.sh"
GATE = ROOT / "scripts/d25_gate.sh"
REALPY = ROOT / ".venv/bin/python"
GUIDS = [f"uid_vid_{n:05d}" for n in range(300, 340)]   # stand-in gate uids
DUIDS = [f"uid_vid_{n:05d}" for n in range(500, 520)]   # stand-in dev uids
D24 = [f"uid_vid_{n:05d}" for n in range(100, 140)]   # stand-in D24 uids
SMOKE = ["uid_vid_00021", "uid_vid_00022"]
HEADS = "".join(f"## 2026-12-11 · Gate-committed · {g}: x\n" for g in ("G-0056", "G-0057", "G-0058"))
WITHDRAWN = ("## 2026-12-11 · Gate-committed · G-0056: x\n## 2026-12-11 · Gate-committed · G-0057: x\n"
             "## 2026-12-11 · Gate-withdrawn · G-0058: pin 0.5\n")
GATE_TXT = 'id = "{g}"\nmetric = "python -m sdb.gate_stats {g} CAND BASE --det-score {d} --light-score {t}"\n'
CFG = {"03": "configs/d25_light03.json", "04": "configs/d25_light04.json", "05": "configs/d10_attempt01.json",
       "06": "configs/d25_light06.json", "07": "configs/d25_light07.json"}


def _src(p):
    return p.read_text()


def _code(p):
    return "\n".join(l for l in _src(p).splitlines() if not l.lstrip().startswith("#"))


def _fn(p, name):
    m = re.search(rf"^{name}\(\) \{{.*?^\}}\n", _src(p), re.S | re.M)
    assert m, name
    return m.group(0)


# ---- static ----

def test_scripts_exist_and_are_executable():
    for p in (DEV, GATE):
        assert p.is_file() and p.stat().st_mode & 0o111, p
        assert _src(p).startswith("#!/usr/bin/env bash\n") and "set -euo pipefail" in _src(p)


def test_configs_exist_for_every_threshold():
    for tag, path in CFG.items():
        assert (ROOT / path).is_file(), path
        assert json.loads((ROOT / path).read_text())["light_score"] == int(tag) / 10


def test_no_d24_outputs_and_literal_det_score():
    for p in (DEV, GATE):
        code = _code(p)
        for tok in ("data/personpath22/", "data/personpath22_kf", "runs/dets_rtdetr/pp22;", "runs/dets_light/pp22;",
                    "runs/d24", "d24_pp22_rtdetr", "d24_pp22_light", "d24_pp22_gt", "results/d24"):
            assert tok not in code, (p.name, tok)
        assert "D24_" not in code and "dancetrack" not in code
        assert 'DET=0.6' in code and '--det-score "$DET"' in _fn(p, "run_arm")
        assert 'TS="taskset -c 0-6,8-11"' in code and "--workers 4" in _fn(p, "run_arm")
        assert "-m sdb.gate_stats" not in code and "pin-d25" not in code and "HOTA" not in code
        assert re.findall(r"from sdb\.gate_stats import [\w, ]+", code) == [
            "from sdb.gate_stats import _d25_gt_manifest, _d25_videos"]   # the GT-manifest structure check only
        assert set(re.findall(r"\$\{?(D2\d_[A-Z_]+)", _src(p))) == {"D25_RESUME", "D25_SMOKE"}
        assert not re.search(r"--force|SKIP|OVERRIDE|--limit|LIMIT|SEQS=\$\{", code)


def test_dev_static_guards_and_arms():
    s, code = _src(DEV), _code(DEV)
    gi = code.index("for g in G-0056 G-0057 G-0058; do")
    assert re.search(r"exit 5", code[gi:gi + 400]) and 'git cat-file -e "HEAD:$f"' in code
    ci = code.index("git status --porcelain -- sdb configs scripts")
    assert gi < code.index("for f in $SAMPLE $D24LIST; do") < code.index('git ls-files --error-unmatch -- "$f"') < ci
    for tok in ("data/personpath22_d25dev", "mkdir", "sha256sum", "sdb.", "rm ", "runs/"):
        assert code.index(tok) > ci, tok
    assert "DATA=data/personpath22_d25dev; KFGT=data/personpath22_d25dev_kf" in s
    assert "DETS=runs/dets_rtdetr/pp22_d25dev; LDETS=runs/dets_light/pp22_d25dev" in s
    assert "MAN=$MDIR/d25_pp22_dev_rtdetr.sha256; LMAN=$MDIR/d25_pp22_dev_light.sha256" in s
    assert "GTMAN=data_manifest/d25_pp22_dev_gt.sha256" in s and "SAMPLE=data_manifest/d25_pp22_dev_videos.txt" in s
    assert re.findall(r"^run_arm \$R/lk8_\w (\S+) \$\(\(N \* 8\)\) --tracker lk --schedules stride8$", s, re.M) == \
        ["$RES/d25_dev_lk8.csv", "$C/d25_dev_lk8_B.csv"]
    assert "for T in 03 04 05 06 07; do" in s
    assert 'run_arm "$R/d10_t${T}_A" "$RES/d25_dev_d10_t$T.csv" $((N * 12)) $(d10args "$T")' in s
    assert 'run_arm "$R/d10_t${T}_B" "$C/d25_dev_d10_t${T}_B.csv" $((N * 12)) $(d10args "$T")' in s
    assert "sdb.rescore" not in code
    i = code.index('sha256sum -c --quiet "$GTMAN"')
    assert code.index('[ -f "$KF" ] ||') < i < code.index('build_cache "$LDETS"')


def test_gate_static_guards_and_arms():
    s, code = _src(GATE), _code(GATE)
    assert "git show HEAD:research/LEDGER.md" in code and not re.search(r"(grep|cat|<)[^\n]* research/LEDGER\.md", code)
    gi = code.index("Gate-committed")
    pin = code.index('case "${PIN_LIGHT:-}" in')
    ti = code.index("git ls-files --error-unmatch -- $GATES")
    lit = code.index('grep -qF -- "--light-score $PIN_LIGHT"')
    sample = code.index("git ls-files --error-unmatch -- $SAMPLE")
    ci = code.index("git status --porcelain -- sdb configs scripts")
    assert gi < pin < ti < lit < sample < ci
    for tok in ("data/personpath22_d25", "mkdir", "sha256sum", "sdb.", "rm ", "runs/"):
        assert code.index(tok) > ci, tok
    assert "DATA=data/personpath22_d25; KFGT=data/personpath22_d25_kf; KFVGT=data/personpath22_d25_kfv" in s
    assert "DETS=runs/dets_rtdetr/pp22_d25; LDETS=runs/dets_light/pp22_d25" in s
    assert "MAN=$MDIR/d25_pp22_gate_rtdetr.sha256; LMAN=$MDIR/d25_pp22_gate_light.sha256" in s
    assert "GTMAN=data_manifest/d25_pp22_gate_gt.sha256" in s and '[ "$N" -eq 40 ]' in s
    arms = [m.group(1) for m in re.finditer(r"^\s*run_arm \$R/(\w+) ", s, re.M)]
    assert arms == ["lk_A", "lk_B", "d10_A", "d10_B", "d10r_A", "d10r_B"]
    assert re.findall(r"^run_arm \$R/lk_\w (\S+) \$\(\(N \* 20\)\) --tracker lk --schedules stride8 stride12$",
                      s, re.M) == ["$LK", "$C/d25_gate_lk_B.csv"]
    assert "LK=$RES/d25_gate_lk.csv; D10=$RES/d25_gate_d10.csv; D10R=$RES/d25_gate_d10_05.csv" in s
    assert 'if [ "$PIN_LIGHT" != 0.5 ]; then' in s
    fn = _fn(GATE, "rescore")
    for tok in ("$TS $PY -m sdb.rescore", '--src "$1"', '--runs "$2"', '--eval-frames "$KF"', '--eval-gt "$KFVGT"',
                '--out "$3"'):
        assert tok in fn, tok
    assert s.count("scripts/ab_check.sh") >= 6


# ---- fixture runs ----

FAKE_PY = r"""#!/bin/bash
all="$*"; echo "PY ${all//$'\n'/ }" >> "$FAKELOG"
mod=""; out=""; prev=""; code=""
for a in "$@"; do
  [ "$prev" = -m ] && mod=$a
  [ "$prev" = -c ] && code=$a
  [ "$prev" = --out ] && out=$a
  prev=$a
done
if [[ "$code" == *"npz model is not"* ]]; then
  echo "MODEL_CHECK" >> "$FAKELOG"; [ "${FAKEMODELBAD:-}" = 1 ] && exit 1
  exit 0
fi
if [ -n "$code" ]; then exec "$REALPY" "$@"; fi
if [ "$mod" = sdb.detect ]; then for q in $FAKESEQS; do echo "$out $q" > "$out/$q.npz"; done; fi
if [ "$mod" = sdb.compare_dets ]; then [ "${FAKECMPBAD:-}" = 1 ] && exit 1; fi
if [ "$mod" = sdb.run_schedules ]; then
  echo "RUN_SCHEDULES" >> "$FAKELOG"
  [ "${FAKERUN:-}" = 1 ] || exit 1
  exec "$REALPY" "$FAKERS" "$@"
fi
if [ "$mod" = sdb.rescore ]; then
  echo "RESCORE" >> "$FAKELOG"
  [ "${FAKERESCOREBAD:-}" = 1 ] && exit 2
  exec "$REALPY" "$FAKERESCORE" "$@"
fi
exit 0
"""

_ARGS = r"""
import hashlib, json, os, subprocess, sys
from pathlib import Path
def opts(mod):
    a, opt, key = sys.argv[sys.argv.index(mod) + 1:], {}, None
    for x in a:
        if x.startswith("--"):
            key = x[2:]; opt.setdefault(key, [])
        else:
            opt[key].append(x)
    return opt
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
head = lambda: subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
"""

FAKE_RS = _ARGS + r"""
opt = opts("sdb.run_schedules")
seqs = opt["seqs"]
ph = {"stride8": 8, "stride12": 12}
n = sum(ph[s] for s in opt["schedules"]) * len(seqs)
out = Path(opt["out"][0]); runs = Path(opt["runs"][0])
runs.mkdir(parents=True, exist_ok=True); (runs / "x.txt").write_text("same\n")
out.write_text("h\n" + "".join(f"r{i}\n" for i in range(n)))
m = {"tracker": opt["tracker"][0], "det_score": float(opt["det-score"][0]),
     "dets_sha256": {q: sha(f"{opt['dets'][0]}/{q}.npz") for q in seqs},
     "eval_frames_sha256": sha(opt["eval-frames"][0]),
     "eval_gt_sha256": {q: sha(f"{opt['eval-gt'][0]}/{q}/gt/gt.txt") for q in seqs}}
if "light-dets" in opt:
    m["carrier_config_sha256"] = sha(opt["carrier-config"][0])
    m["light_dets_sha256"] = {q: sha(f"{opt['light-dets'][0]}/{q}.npz") for q in seqs}
m["git_commit"] = head()
bad = os.environ.get("FAKEMETABAD")
if bad == "git_commit_all":
    m["git_commit"] = "1" * 40
elif bad == "lk_eval_gt" and m["tracker"] == "lk":
    m["eval_gt_sha256"] = {q: "0" * 64 for q in seqs}
elif bad and bad != "lk_eval_gt" and m["tracker"] == "light":
    m[bad] = "0" * 64
Path(str(out) + ".meta.json").write_text(json.dumps(m))
"""

FAKE_RESCORE = _ARGS + r"""
opt = opts("sdb.rescore")
src, out, gt = Path(opt["src"][0]), Path(opt["out"][0]), Path(opt["eval-gt"][0])
m = json.loads(Path(str(src) + ".meta.json").read_text())
body = src.read_text()
if os.environ.get("FAKEVISDIFF") == "1" and "_B" in out.name:
    body = body.replace("r0\n", "rX\n", 1)   # same row count, other content
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(body)
m["eval_gt_sha256"] = {q: sha(gt / q / "gt/gt.txt") for q in m["dets_sha256"]}
m["rescored_from"] = sha(src)
m["rescore_git_commit"] = head()
bad = os.environ.get("FAKEVISMETABAD")
if bad == "rescored_from":
    m["rescored_from"] = "0" * 64
elif bad == "amodal":
    m["eval_gt_sha256"] = json.loads(Path(str(src) + ".meta.json").read_text())["eval_gt_sha256"]
Path(str(out) + ".meta.json").write_text(json.dumps(m))
"""


def _git(t, *a):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=t, check=True,
                          capture_output=True, text=True).stdout


def _prep(t, data, uids, kfv=True):
    """Frames, full GT, keyframes.json, kf and kfv trees as sdb.personpath prepare writes them."""
    for q in uids:
        (t / data / q / "img1").mkdir(parents=True, exist_ok=True)
        (t / data / q / "img1/00000001.jpg").write_bytes(b"j")
        (t / data / q / "gt").mkdir(parents=True, exist_ok=True)
        (t / data / q / "gt/gt.txt").write_text(f"1,1,1,1,2,2,1,1,1\n3,{q[-2:]},1,1,2,2,1,1,1\n")
        (t / f"{data}_kf" / q / "gt").mkdir(parents=True, exist_ok=True)
        (t / f"{data}_kf" / q / "gt/gt.txt").write_text(f"1,1,1,1,2,2,1,1,1\n1,{q[-2:]},1,1,9,9,1,1,1\n")
        if kfv:
            (t / f"{data}_kfv" / q / "gt").mkdir(parents=True, exist_ok=True)
            (t / f"{data}_kfv" / q / "gt/gt.txt").write_text(f"1,1,1,1,2,2,1,1,1\n")
    (t / data / "keyframes.json").write_text(json.dumps({q: [1] for q in sorted(uids)}))
    if kfv:
        (t / f"{data}_kfv").mkdir(parents=True, exist_ok=True)
        (t / f"{data}_kfv/dropped.json").write_text(json.dumps({q: 0 for q in sorted(uids)}))


def _gtman(t, data, uids, name):
    files = ([f"{data}/{q}/gt/gt.txt" for q in uids] + [f"{data}/keyframes.json"]
             + [f"{data}_kf/{q}/gt/gt.txt" for q in uids] + [f"{data}_kfv/{q}/gt/gt.txt" for q in uids]
             + [f"{data}_kfv/dropped.json"])
    (t / "data_manifest" / name).write_text("".join(
        f"{hashlib.sha256((t / f).read_bytes()).hexdigest()}  {f}\n" for f in files))


def _base(t, script):
    (t / "scripts").mkdir(parents=True)
    shutil.copy(script, t / "scripts" / script.name)
    shutil.copy(ROOT / "scripts/ab_check.sh", t / "scripts/ab_check.sh")
    (t / "sdb").mkdir()
    for f in ("__init__.py", "gate_stats.py"):   # the GT-manifest structure check imports sdb.gate_stats
        shutil.copy(ROOT / "sdb" / f, t / "sdb" / f)
    (t / "research/gates").mkdir(parents=True)
    (t / "configs").mkdir()
    for path in CFG.values():
        shutil.copy(ROOT / path, t / path)
    (t / "data_manifest").mkdir()
    (t / "data_manifest/d24_pp22_videos.txt").write_text("".join(q + "\n" for q in D24))
    (t / ".gitignore").write_text("data/\nruns/\nresults/\nfake.log\n__pycache__/\n")
    fake = t / ".venv/bin"
    fake.mkdir(parents=True)
    (fake / "python").write_text(FAKE_PY)
    (fake / "python").chmod(0o755)
    (t / "fake_rs.py").write_text(FAKE_RS)
    (t / "fake_rescore.py").write_text(FAKE_RESCORE)


def _commit(t):
    _git(t, "init", "-q")
    _git(t, "add", "-A")
    _git(t, "commit", "-q", "--allow-empty", "-m", "fixture")


def _smoke(t):
    _prep(t, "runs/scratch/pp22_smoke", SMOKE)
    (t / "runs/scratch/pp22_smoke_videos.txt").write_text("".join(q + "\n" for q in SMOKE))


def _dev_fixture(t, uids=DUIDS, gtman=True, smoke=False, gate_file=None, ledger=""):
    _base(t, DEV)
    (t / "research/LEDGER.md").write_text(ledger)
    if gate_file:
        (t / f"research/gates/{gate_file}.toml").write_text("x\n")
    (t / "data_manifest/d25_pp22_dev_videos.txt").write_text("".join(q + "\n" for q in reversed(uids)))
    if smoke:
        _smoke(t)
    else:
        _prep(t, "data/personpath22_d25dev", uids)
        if gtman:
            _gtman(t, "data/personpath22_d25dev", uids, "d25_pp22_dev_gt.sha256")
    _commit(t)


def _gate_fixture(t, ledger=HEADS, pin="0.6", gates=None, uids=GUIDS, gtman=True, smoke=False, dev=DUIDS):
    _base(t, GATE)
    (t / "research/LEDGER.md").write_text(ledger)
    if gates is None:
        names = ("G-0056", "G-0057") if "withdrawn · G-0058" in ledger else ("G-0056", "G-0057", "G-0058")
        gates = {g: (pin, "0.6") for g in names}
    for g, (lt, d) in gates.items():
        (t / f"research/gates/{g}.toml").write_text(GATE_TXT.format(g=g, t=lt, d=d))
    (t / "data_manifest/d25_pp22_dev_videos.txt").write_text("".join(q + "\n" for q in dev))
    (t / "data_manifest/d25_pp22_gate_videos.txt").write_text("".join(q + "\n" for q in reversed(uids)))
    if smoke:
        _smoke(t)
    else:
        _prep(t, "data/personpath22_d25", uids)
        if gtman:
            _gtman(t, "data/personpath22_d25", uids, "d25_pp22_gate_gt.sha256")
    _commit(t)


def _run(t, script, env, seqs):
    log = t / "fake.log"
    p = subprocess.run(["bash", f"scripts/{script.name}"], cwd=t, capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin", "FAKELOG": str(log), "FAKESEQS": " ".join(seqs),
                            "REALPY": str(REALPY), "FAKERS": str(t / "fake_rs.py"),
                            "FAKERESCORE": str(t / "fake_rescore.py"), "HOME": str(t), **env})
    return p.returncode, p.stdout + p.stderr, (log.read_text() if log.exists() else "")


def _dev(t, env=None, seqs=DUIDS):
    return _run(t, DEV, env or {}, seqs)


def _gate(t, env=None, seqs=GUIDS):
    return _run(t, GATE, {"PIN_LIGHT": "0.6"} if env is None else env, seqs)


def _made(t):
    out = []
    for p in t.rglob("*"):
        r = p.relative_to(t)
        if ".git" in r.parts or r.parts[0] in ("data", "scripts", "research", "configs", ".venv", "sdb"):
            continue
        if str(r).startswith("runs/scratch/pp22_smoke") or r.name in (
                "fake.log", "fake_rs.py", "fake_rescore.py", ".gitignore", "d24_pp22_videos.txt",
                "d25_pp22_dev_videos.txt", "d25_pp22_gate_videos.txt", "d25_pp22_dev_gt.sha256",
                "d25_pp22_gate_gt.sha256"):
            continue
        if p.is_file():
            out.append(str(r))
    return sorted(out)


# ---- d25_dev.sh ----

def test_dev_refuses_when_any_gate_file_exists(tmp_path):
    for i, g in enumerate(("G-0056", "G-0057", "G-0058")):
        t = tmp_path / f"c{i}"   # committed
        _dev_fixture(t, gate_file=g)
        rc, out, log = _dev(t)
        assert rc == 5 and g in out and log == "" and _made(t) == [], out
        t = tmp_path / f"u{i}"   # untracked in the working tree
        _dev_fixture(t)
        (t / f"research/gates/{g}.toml").write_text("x\n")
        rc, out, log = _dev(t)
        assert rc == 5 and g in out and log == "" and _made(t) == []
        t = tmp_path / f"d{i}"   # committed, then deleted from the working tree only
        _dev_fixture(t, gate_file=g)
        (t / f"research/gates/{g}.toml").unlink()
        rc, out, log = _dev(t)
        assert rc == 5 and log == ""


def test_dev_refuses_uncommitted_list_dirty_tree_or_d24_overlap(tmp_path):
    t = tmp_path / "changed"
    _dev_fixture(t)
    (t / "data_manifest/d25_pp22_dev_videos.txt").write_text("".join(q + "\n" for q in DUIDS))   # reordered
    rc, out, log = _dev(t)
    assert rc == 5 and "d25_pp22_dev_videos.txt" in out and log == ""
    t = tmp_path / "untracked"
    _dev_fixture(t)
    _git(t, "rm", "-q", "--cached", "data_manifest/d25_pp22_dev_videos.txt")
    _git(t, "commit", "-q", "-m", "untrack")
    rc, out, log = _dev(t)
    assert rc == 5 and log == ""
    for i, path in enumerate(("sdb/x.py", "configs/d25_light03.json", "scripts/d25_dev.sh")):
        t = tmp_path / f"dirty{i}"
        _dev_fixture(t)
        p = t / path
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a") as fh:
            fh.write("# edited\n")
        rc, out, log = _dev(t)
        assert rc == 5 and "dirty" in out and log == "", path
    t = tmp_path / "d24"
    _dev_fixture(t, uids=DUIDS[:-1] + [D24[3]])
    rc, out, log = _dev(t, seqs=DUIDS[:-1] + [D24[3]])
    assert rc == 5 and D24[3] in out and log == "" and _made(t) == []


def test_dev_refuses_existing_manifest_without_resume(tmp_path):
    for i, name in enumerate(("d25_pp22_dev_light.sha256", "d25_pp22_dev_rtdetr.sha256")):
        t = tmp_path / str(i)
        _dev_fixture(t)
        (t / "data_manifest" / name).write_text("anything\n")
        for v in (None, "0", "yes"):
            rc, out, log = _dev(t, {} if v is None else {"D25_RESUME": v})
            assert rc == 7 and "D25_RESUME=1" in out and log == "" and not (t / "runs").exists(), (name, v)
        assert (t / "data_manifest" / name).read_text() == "anything\n"


def test_dev_exit_4_on_bad_list_or_data(tmp_path):
    t = tmp_path / "21"
    _dev_fixture(t, uids=DUIDS + ["uid_vid_00999"])
    rc, out, log = _dev(t)
    assert rc == 4 and "21 uids" in out and log == ""
    t = tmp_path / "dup"
    _dev_fixture(t, uids=DUIDS[:-1] + [DUIDS[0]])
    rc, out, log = _dev(t)
    assert rc == 4 and "repeated" in out and log == ""
    t = tmp_path / "noimg"
    _dev_fixture(t)
    shutil.rmtree(t / f"data/personpath22_d25dev/{DUIDS[7]}/img1")
    rc, out, log = _dev(t)
    assert rc == 4 and DUIDS[7] in out and log == ""
    for name, f in (("kf", f"data/personpath22_d25dev_kf/{DUIDS[5]}/gt/gt.txt"),
                    ("kfv", f"data/personpath22_d25dev_kfv/{DUIDS[5]}/gt/gt.txt"),
                    ("keyframes", "data/personpath22_d25dev/keyframes.json"),
                    ("dropped", "data/personpath22_d25dev_kfv/dropped.json"),
                    ("full", f"data/personpath22_d25dev/{DUIDS[9]}/gt/gt.txt")):
        t = tmp_path / f"mod_{name}"
        _dev_fixture(t)
        with open(t / f, "a") as fh:
            fh.write("\n")
        rc, out, log = _dev(t)
        assert rc == 4 and "d25_pp22_dev_gt.sha256" in out and log == "" and _made(t) == [], (name, out)
    t = tmp_path / "noman"
    _dev_fixture(t, gtman=False)
    rc, out, log = _dev(t)
    assert rc == 4 and log == ""
    t = tmp_path / "uncommitted_man"
    _dev_fixture(t)
    with open(t / "data_manifest/d25_pp22_dev_gt.sha256", "a") as fh:
        fh.write("\n")
    rc, out, log = _dev(t)
    assert rc == 5 and "d25_pp22_dev_gt.sha256" in out and log == ""


def test_dev_fake_pass_call_order_and_manifests(tmp_path):
    _dev_fixture(tmp_path)
    rc, out, log = _dev(tmp_path)
    assert rc == 1, out   # the fake run_schedules fails on the first arm
    calls = [l for l in log.splitlines() if l.startswith(("PY", "RUN", "MODEL")) and "_d25_gt_manifest" not in l]
    seqs = " ".join(sorted(DUIDS))
    assert "sdb.detect --model mobilenet_v3_large_fpn --data data/personpath22_d25dev" in calls[0]
    assert calls[0].endswith(f"--seqs {seqs} --out runs/dets_light/pp22_d25dev")
    assert calls[1].endswith("--out runs/dets_light/pp22_d25dev_check")
    assert calls[3] == "MODEL_CHECK"
    assert "sdb.compare_dets runs/dets_light/pp22_d25dev runs/dets_light/pp22_d25dev_check" in calls[4]
    assert "sdb.detect --model rtdetr_r50vd --deterministic --data data/personpath22_d25dev" in calls[5]
    assert "sdb.compare_dets runs/dets_rtdetr/pp22_d25dev runs/dets_rtdetr/pp22_d25dev_check" in calls[9]
    rs = calls[10]
    assert "sdb.run_schedules --data data/personpath22_d25dev" in rs and "--det-score 0.6" in rs
    assert "--eval-frames data/personpath22_d25dev/keyframes.json --eval-gt data/personpath22_d25dev_kf " in rs
    assert "--tracker lk --schedules stride8 --runs runs/d25_dev/lk8_A" in rs
    for name, d in (("d25_pp22_dev_light.sha256", "runs/dets_light/pp22_d25dev"),
                    ("d25_pp22_dev_rtdetr.sha256", "runs/dets_rtdetr/pp22_d25dev")):
        man = (tmp_path / "data_manifest" / name).read_text().splitlines()
        assert man == [hashlib.sha256((d + " " + q + "\n").encode()).hexdigest() + f"  {d}/{q}.npz"
                       for q in sorted(DUIDS)]
    assert "HOTA" not in out


def test_dev_full_fake_pass_and_meta_check(tmp_path):
    _dev_fixture(tmp_path)
    rc, out, log = _dev(tmp_path, {"FAKERUN": "1"})
    assert rc == 0, out
    assert "d25 dev: A == B (6 arms, 20 uids)" in out
    assert log.count("RUN_SCHEDULES") == 12 and "RESCORE" not in log
    assert len((tmp_path / "results/d25_dev_lk8.csv").read_text().splitlines()) == 20 * 8 + 1
    runs = [l for l in log.splitlines() if "sdb.run_schedules" in l]
    for tag, cfg in CFG.items():
        assert len((tmp_path / f"results/d25_dev_d10_t{tag}.csv").read_text().splitlines()) == 20 * 12 + 1
        assert (tmp_path / f"runs/d25_dev/check/d25_dev_d10_t{tag}_B.csv").exists()
        m = json.loads((tmp_path / f"results/d25_dev_d10_t{tag}.csv.meta.json").read_text())
        assert m["carrier_config_sha256"] == hashlib.sha256((ROOT / cfg).read_bytes()).hexdigest()
        mine = [l for l in runs if f"--carrier-config {cfg} " in l]
        assert len(mine) == 2 and all("--tracker light --light-dets runs/dets_light/pp22_d25dev" in l and
                                      "--schedules stride12" in l for l in mine)
    for bad in ("eval_frames_sha256", "light_dets_sha256", "carrier_config_sha256", "git_commit", "git_commit_all",
                "lk_eval_gt"):
        t = tmp_path / bad
        _dev_fixture(t)
        rc, out, log = _dev(t, {"FAKERUN": "1", "FAKEMETABAD": bad})
        assert rc == 6 and "meta mismatch" in out, bad


def test_dev_smaller_set_and_smoke(tmp_path):
    t = tmp_path / "small"
    _dev_fixture(t, uids=DUIDS[:17])
    rc, out, log = _dev(t, {"FAKERUN": "1"}, DUIDS[:17])
    assert rc == 0 and "17 uids" in out, out
    assert len((t / "results/d25_dev_d10_t05.csv").read_text().splitlines()) == 17 * 12 + 1
    t = tmp_path / "smoke"
    _dev_fixture(t, smoke=True)
    rc, out, log = _dev(t, {"FAKERUN": "1", "D25_SMOKE": "1"}, SMOKE)
    assert rc == 0, out
    assert "--data runs/scratch/pp22_smoke " in log and "--out runs/scratch/d25_dev_smoke/dets_light/pp22_d25dev" in log
    assert "--eval-frames runs/scratch/pp22_smoke/keyframes.json --eval-gt runs/scratch/pp22_smoke_kf " in log
    assert len((t / "runs/scratch/d25_dev_smoke/results/d25_dev_lk8.csv").read_text().splitlines()) == 2 * 8 + 1
    assert not (t / "results").exists() and not (t / "data_manifest/d25_pp22_dev_rtdetr.sha256").exists()
    assert "data/personpath22" not in log
    for i, lst in enumerate(("d25_pp22_dev_videos.txt", "d24_pp22_videos.txt")):
        t = tmp_path / f"overlap{i}"
        _dev_fixture(t, smoke=True)
        p = t / "data_manifest" / lst
        p.write_text(p.read_text() + SMOKE[1] + "\n")
        _git(t, "commit", "-qam", "overlap")
        rc, out, log = _dev(t, {"D25_SMOKE": "1"}, SMOKE)
        assert rc == 5 and SMOKE[1] in out and log == "", lst


# ---- d25_gate.sh ----

def test_gate_refuses_without_each_heading(tmp_path):
    for i, g in enumerate(("G-0056", "G-0057", "G-0058")):
        t = tmp_path / str(i)
        _gate_fixture(t, ledger="".join(l + "\n" for l in HEADS.splitlines() if g not in l))
        rc, out, log = _gate(t)
        assert rc == 5 and f"Gate-committed · {g}" in out and log == "" and _made(t) == [], out
    t = tmp_path / "uncommitted"
    _gate_fixture(t, ledger="".join(l + "\n" for l in HEADS.splitlines() if "G-0057" not in l))
    (t / "research/LEDGER.md").write_text(HEADS)
    rc, out, log = _gate(t)
    assert rc == 5 and "G-0057" in out and log == ""


def test_gate_pin_light_and_withdrawn_g0058(tmp_path):
    cases = [({}, HEADS, None), ({"PIN_LIGHT": ""}, HEADS, None), ({"PIN_LIGHT": "0.45"}, HEADS, None),
             ({"PIN_LIGHT": "0.60"}, HEADS, None), ({"PIN_LIGHT": ".6"}, HEADS, None),
             ({"PIN_LIGHT": "0.5"}, HEADS, None),                               # pin 0.5 but G-0058 not withdrawn
             ({"PIN_LIGHT": "0.6"}, WITHDRAWN, None),                           # withdrawn but pin is not 0.5
             ({"PIN_LIGHT": "0.6"}, HEADS, {"G-0056": ("0.6", "0.6"), "G-0057": ("0.6", "0.6"),
                                            "G-0058": ("0.4", "0.6")}),        # a gate file names another pin
             ({"PIN_LIGHT": "0.6"}, HEADS, {"G-0056": ("0.6", "0.6"), "G-0057": ("0.6", "0.5"),
                                            "G-0058": ("0.6", "0.6")}),        # another det-score
             ({"PIN_LIGHT": "0.6"}, HEADS, {"G-0056": ("0.6", "0.6"), "G-0057": ("0.6", "0.6")}),   # G-0058 file absent
             ({"PIN_LIGHT": "0.5"}, WITHDRAWN, {"G-0056": ("0.5", "0.6"), "G-0057": ("0.6", "0.6")})]
    for i, (env, ledger, gates) in enumerate(cases):
        t = tmp_path / str(i)
        _gate_fixture(t, ledger=ledger, pin=env.get("PIN_LIGHT") or "0.6", gates=gates)
        rc, out, log = _gate(t, env)
        assert rc == 5 and "refusing" in out and log == "" and _made(t) == [], (env, gates, out)
    t = tmp_path / "two"
    _gate_fixture(t)
    with open(t / "research/gates/G-0056.toml", "a") as fh:
        fh.write('comparison = "--light-score 0.5"\n')
    _git(t, "commit", "-qam", "two light thresholds")
    rc, out, log = _gate(t)
    assert rc == 5 and log == ""
    t = tmp_path / "mod"
    _gate_fixture(t)
    with open(t / "research/gates/G-0057.toml", "a") as fh:
        fh.write("# note\n")
    rc, out, log = _gate(t)
    assert rc == 5 and log == ""


def test_gate_refuses_lists_overlap_dirty_and_manifests(tmp_path):
    t = tmp_path / "changed"
    _gate_fixture(t)
    (t / "data_manifest/d25_pp22_gate_videos.txt").write_text("".join(q + "\n" for q in GUIDS))
    rc, out, log = _gate(t)
    assert rc == 5 and "d25_pp22_gate_videos.txt" in out and log == ""
    for i, other in enumerate((D24[0], DUIDS[0])):   # a gate uid that is a D24 or a dev video
        t = tmp_path / f"ov{i}"
        uids = GUIDS[:-1] + [other]
        _gate_fixture(t, uids=uids)
        rc, out, log = _gate(t, None, uids)
        assert rc == 5 and other in out and log == "" and _made(t) == []
    t = tmp_path / "dirty"
    _gate_fixture(t)
    (t / "sdb/x.py").write_text("x = 1\n")
    rc, out, log = _gate(t)
    assert rc == 5 and "dirty" in out and log == ""
    for i, name in enumerate(("d25_pp22_gate_light.sha256", "d25_pp22_gate_rtdetr.sha256")):
        t = tmp_path / f"m{i}"
        _gate_fixture(t)
        (t / "data_manifest" / name).write_text("anything\n")
        rc, out, log = _gate(t)
        assert rc == 7 and "D25_RESUME=1" in out and log == "" and not (t / "runs").exists()


def test_gate_exit_4_on_bad_list_or_data(tmp_path):
    t = tmp_path / "39"
    _gate_fixture(t, uids=GUIDS[:-1])
    rc, out, log = _gate(t, None, GUIDS[:-1])
    assert rc == 4 and "need 40" in out and log == ""
    t = tmp_path / "nokfv"
    _gate_fixture(t)
    (t / f"data/personpath22_d25_kfv/{GUIDS[3]}/gt/gt.txt").unlink()
    rc, out, log = _gate(t)
    assert rc == 4 and GUIDS[3] in out and log == ""
    for name, f in (("kfv", f"data/personpath22_d25_kfv/{GUIDS[5]}/gt/gt.txt"),
                    ("dropped", "data/personpath22_d25_kfv/dropped.json"),
                    ("keyframes", "data/personpath22_d25/keyframes.json")):
        t = tmp_path / f"mod_{name}"
        _gate_fixture(t)
        with open(t / f, "a") as fh:
            fh.write("\n")
        rc, out, log = _gate(t)
        assert rc == 4 and "d25_pp22_gate_gt.sha256" in out and log == "" and _made(t) == [], name
    t = tmp_path / "noman"
    _gate_fixture(t, gtman=False)
    rc, out, log = _gate(t)
    assert rc == 4 and log == ""


def test_gate_fake_pass_call_order(tmp_path):
    _gate_fixture(tmp_path)
    rc, out, log = _gate(tmp_path)
    assert rc == 1, out
    calls = [l for l in log.splitlines() if l.startswith(("PY", "RUN", "MODEL")) and "_d25_gt_manifest" not in l]
    assert "sdb.detect --model mobilenet_v3_large_fpn --data data/personpath22_d25 " in calls[0]
    assert calls[0].endswith("--out runs/dets_light/pp22_d25") and calls[1].endswith("--out runs/dets_light/pp22_d25_check")
    assert calls[5].endswith("--out runs/dets_rtdetr/pp22_d25") and "--deterministic" in calls[5]
    rs = calls[10]
    assert "sdb.run_schedules --data data/personpath22_d25 " in rs and "--det-score 0.6" in rs
    assert "--eval-frames data/personpath22_d25/keyframes.json --eval-gt data/personpath22_d25_kf " in rs
    assert "--tracker lk --schedules stride8 stride12 --runs runs/d25_gate/lk_A" in rs
    assert (tmp_path / "data_manifest/d25_pp22_gate_rtdetr.sha256").exists()


def _vis_calls(log):
    return [l for l in log.splitlines() if "sdb.rescore" in l]


def test_gate_full_fake_pass_rescore_and_ab(tmp_path):
    _gate_fixture(tmp_path)
    rc, out, log = _gate(tmp_path, {"PIN_LIGHT": "0.6", "FAKERUN": "1"})
    assert rc == 0, out
    assert "d25 gate: A == B (3 arms amodal and visible, PIN_LIGHT 0.6, 40 uids)" in out
    assert log.count("RUN_SCHEDULES") == 6 and log.count("RESCORE") == 6
    res = tmp_path / "results"
    assert len((res / "d25_gate_lk.csv").read_text().splitlines()) == 40 * 20 + 1
    for name in ("d25_gate_d10.csv", "d25_gate_d10_05.csv"):
        assert len((res / name).read_text().splitlines()) == 40 * 12 + 1
    for name in ("d25_gate_lk", "d25_gate_d10", "d25_gate_d10_05"):
        assert (res / f"{name}_vis.csv").read_text() == (res / f"{name}.csv").read_text()
        assert (tmp_path / f"runs/d25_gate/check/{name}_B_vis.csv").exists()
    runs = [l for l in log.splitlines() if "sdb.run_schedules" in l]
    assert sum("--carrier-config configs/d25_light06.json " in l for l in runs) == 2
    assert sum("--carrier-config configs/d10_attempt01.json " in l for l in runs) == 2
    vis = _vis_calls(log)
    want = [("results/d25_gate_lk.csv", "runs/d25_gate/lk_A", "results/d25_gate_lk_vis.csv"),
            ("runs/d25_gate/check/d25_gate_lk_B.csv", "runs/d25_gate/lk_B", "runs/d25_gate/check/d25_gate_lk_B_vis.csv"),
            ("results/d25_gate_d10.csv", "runs/d25_gate/d10_A", "results/d25_gate_d10_vis.csv"),
            ("runs/d25_gate/check/d25_gate_d10_B.csv", "runs/d25_gate/d10_B",
             "runs/d25_gate/check/d25_gate_d10_B_vis.csv"),
            ("results/d25_gate_d10_05.csv", "runs/d25_gate/d10r_A", "results/d25_gate_d10_05_vis.csv"),
            ("runs/d25_gate/check/d25_gate_d10_05_B.csv", "runs/d25_gate/d10r_B",
             "runs/d25_gate/check/d25_gate_d10_05_B_vis.csv")]
    for line, (src, runs_dir, o) in zip(vis, want):
        assert (f"--src {src} --runs {runs_dir} --eval-frames data/personpath22_d25/keyframes.json "
                f"--eval-gt data/personpath22_d25_kfv --out {o}") in line, line
    assert len(vis) == 6


def test_gate_pin_0_5_withdrawn_skips_ref_arm(tmp_path):
    _gate_fixture(tmp_path, ledger=WITHDRAWN, pin="0.5")
    rc, out, log = _gate(tmp_path, {"PIN_LIGHT": "0.5", "FAKERUN": "1"})
    assert rc == 0, out
    assert log.count("RUN_SCHEDULES") == 4 and log.count("RESCORE") == 4
    assert "2 arms amodal and visible, PIN_LIGHT 0.5" in out
    assert not (tmp_path / "results/d25_gate_d10_05.csv").exists()
    assert "--carrier-config configs/d10_attempt01.json" in log


def test_gate_rescore_failure_vis_mismatch_and_meta(tmp_path):
    t = tmp_path / "fail"
    _gate_fixture(t)
    rc, out, log = _gate(t, {"PIN_LIGHT": "0.6", "FAKERUN": "1", "FAKERESCOREBAD": "1"})
    assert rc == 1 and log.count("RESCORE") == 1
    t = tmp_path / "visdiff"
    _gate_fixture(t)
    rc, out, log = _gate(t, {"PIN_LIGHT": "0.6", "FAKERUN": "1", "FAKEVISDIFF": "1"})
    assert rc == 3 and "A != B" in out
    for bad in ("rescored_from", "amodal"):
        t = tmp_path / f"vis_{bad}"
        _gate_fixture(t)
        rc, out, log = _gate(t, {"PIN_LIGHT": "0.6", "FAKERUN": "1", "FAKEVISMETABAD": bad})
        assert rc == 6 and "meta mismatch" in out, bad
    for bad in ("carrier_config_sha256", "eval_frames_sha256", "git_commit_all", "lk_eval_gt"):
        t = tmp_path / bad
        _gate_fixture(t)
        rc, out, log = _gate(t, {"PIN_LIGHT": "0.6", "FAKERUN": "1", "FAKEMETABAD": bad})
        assert rc == 6 and "meta mismatch" in out, bad


def test_gate_smoke(tmp_path):
    t = tmp_path / "ok"
    _gate_fixture(t, smoke=True)
    rc, out, log = _gate(t, {"PIN_LIGHT": "0.6", "FAKERUN": "1", "D25_SMOKE": "1"}, SMOKE)
    assert rc == 0, out
    assert "--eval-gt runs/scratch/pp22_smoke_kfv --out runs/scratch/d25_gate_smoke/results/d25_gate_lk_vis.csv" in log
    assert len((t / "runs/scratch/d25_gate_smoke/results/d25_gate_lk.csv").read_text().splitlines()) == 2 * 20 + 1
    assert not (t / "results").exists() and not (t / "data_manifest/d25_pp22_gate_rtdetr.sha256").exists()
    assert "data/personpath22" not in log
    t = tmp_path / "overlap"
    _gate_fixture(t, smoke=True, uids=GUIDS[:-1] + [SMOKE[0]])
    rc, out, log = _gate(t, {"PIN_LIGHT": "0.6", "D25_SMOKE": "1"}, SMOKE)
    assert rc == 5 and SMOKE[0] in out and log == ""


# ---- final-review fix: the GT manifest's structure (gate_stats._d25_gt_manifest) before any cache ----

def _bad_structure(t, data, uids, name, how):
    """Rewrite and commit a GT manifest that still passes sha256sum -c but is not the five-kind d25 layout."""
    m = t / "data_manifest" / name
    lines = m.read_text().splitlines()
    if how == "no_dropped":
        lines = [x for x in lines if not x.endswith("dropped.json")]
    elif how == "frames_line":
        f = f"{data}/{uids[0]}/img1/00000001.jpg"
        lines.append(f"{hashlib.sha256((t / f).read_bytes()).hexdigest()}  {f}")
    elif how == "dot_paths":
        lines = [x[:66] + "./" + x[66:] for x in lines]
    m.write_text("".join(x + "\n" for x in lines))
    _git(t, "commit", "-qam", f"gt manifest {how}")
    assert subprocess.run(["sha256sum", "-c", "--quiet", str(m)], cwd=t).returncode == 0


def test_gt_manifest_structure_checked_before_any_cache(tmp_path):
    for how in ("no_dropped", "frames_line", "dot_paths"):
        t = tmp_path / f"dev_{how}"
        _dev_fixture(t)
        _bad_structure(t, "data/personpath22_d25dev", DUIDS, "d25_pp22_dev_gt.sha256", how)
        rc, out, log = _dev(t)
        assert rc == 4 and "d25_pp22_dev_gt.sha256" in out and "structure" in out, (how, out)
        assert "sdb." not in log.replace("sdb.gate_stats", "") and _made(t) == [], how
        t = tmp_path / f"gate_{how}"
        _gate_fixture(t)
        _bad_structure(t, "data/personpath22_d25", GUIDS, "d25_pp22_gate_gt.sha256", how)
        rc, out, log = _gate(t)
        assert rc == 4 and "d25_pp22_gate_gt.sha256" in out and "structure" in out, (how, out)
        assert "sdb." not in log.replace("sdb.gate_stats", "") and _made(t) == [], how


def test_gt_manifest_structure_check_in_scripts():
    for p, pre, n in ((DEV, "personpath22_d25dev", "-"), (GATE, "personpath22_d25", "40")):
        code = _code(p)
        i = code.index("_d25_gt_manifest")
        assert code.index('sha256sum -c --quiet "$GTMAN"') < i < code.index('build_cache "$LDETS"')
        assert f'"$GTMAN" "$VIDEOS" {pre} {n}' in code and re.search(r"exit 4", code[i:i + 900])
