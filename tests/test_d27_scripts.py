"""Static and fixture checks of scripts/d27_caltech.sh (D27 gate run, G-0062..G-0064, on 40 Caltech videos). The
script is never run on real data here: guards and passes run in temporary fixture repositories with a fake
.venv/bin/python (sdb.detect writes stand-in caches; sdb.run_schedules fails, or with FAKERUN=1 writes a stand-in
CSV, run dir and meta through the real interpreter; `python -c` code, the GT-manifest structure check and the meta
check, runs on the real interpreter against the fixture's copy of sdb/gate_stats.py)."""
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "scripts/d27_caltech.sh"
REALPY = ROOT / ".venv/bin/python"
SEQS = [f"c{n // 10:02d}_V{n:03d}" for n in range(100, 140)]   # 40 stand-in sample seqs
SMOKE = ["c07_V010", "c01_V000"]   # sample positions 60-61 (runs/scratch/cal_smoke)
HEADS = "".join(f"## 2026-12-23 · Gate-committed · {g}: x\n" for g in ("G-0062", "G-0063", "G-0064"))
GATE = 'id = "{g}"\nmetric = "python -m sdb.gate_stats {g} ... --det-score {t} (pinned)."\n'


def _src():
    return RUN.read_text()


def _code():
    return "\n".join(l for l in _src().splitlines() if not l.lstrip().startswith("#"))


def _fn(name):
    m = re.search(rf"^{name}\(\) \{{.*?^\}}\n", _src(), re.S | re.M)
    assert m, name
    return m.group(0)


# ---- static ----

def test_script_exists_and_is_executable():
    assert RUN.is_file() and RUN.stat().st_mode & 0o111
    assert _src().startswith("#!/usr/bin/env bash\n") and "set -euo pipefail" in _src()


def test_guards_before_any_data_access():
    s, code = _src(), _code()
    assert "for g in G-0062 G-0063 G-0064; do" in s and "git show HEAD:research/LEDGER.md" in code
    assert not re.search(r"(grep|cat|<)[^\n]* research/LEDGER\.md", code)
    gi = code.index("Gate-committed")
    assert re.search(r"exit 5", code[gi:gi + 300])
    pin0 = code.index('[ "${PIN:-}" = 0.6 ]')
    ti = code.index("git ls-files --error-unmatch -- $GATES")
    pin = code.index('grep -qF -- "--det-score $PIN"')
    sample = code.index("git ls-files --error-unmatch -- $SAMPLE")
    ci = code.index("git status --porcelain -- sdb configs scripts")
    assert gi < pin0 < ti < pin < sample < ci
    assert 'git show "HEAD:$f"' in code and not re.search(r'grep[^\n]*"\$f"', code)
    for tok in ("data/caltech", "mkdir", "sha256sum", "sdb.", "rm ", "runs/"):
        assert code.index(tok) > ci, tok
    assert "personpath" not in code and "dancetrack" not in code
    assert code.replace("research/diagnostics/pp22_frames_sha256.py", "").count("pp22") == 0


def test_gt_check_and_structure_check_before_any_cache():
    s, code = _src(), _code()
    assert "GTMAN=data_manifest/d27_caltech_gt.sha256" in s
    c = code.index('sha256sum -c --quiet "$GTMAN"')
    st = code.index("from sdb.gate_stats import _d27_gt_manifest, _d27_videos")
    first = min(code.index(x) for x in ('build_cache "$LDETS"', "build_cache() {", "HEAD0=$(git rev-parse HEAD)"))
    assert code.index('[ -f "$KF" ] ||') < c < st < first
    assert re.search(r"exit 4", code[c:c + 200]) and re.search(r"exit 4", code[st:st + 900])
    assert '"$GTMAN" "$VIDEOS" "$DATA" "$NARG"' in code
    assert "HEAD0=$(git rev-parse HEAD)" in s


def test_order_caches_manifests_then_runs():
    s = _src()
    seq = ['build_cache "$LDETS" --model $LM\n', 'build_cache "${LDETS}_check" --model $LM\n',
           'model_check $LM "$LDETS" "${LDETS}_check"\n', 'compare "$LDETS" "${LDETS}_check"\n',
           'write_manifest "$LMAN" "$LDETS"\n',
           'build_cache "$DETS" --model rtdetr_r50vd --deterministic\n',
           'build_cache "${DETS}_check" --model rtdetr_r50vd --deterministic\n',
           'model_check rtdetr_r50vd "$DETS" "${DETS}_check"\n', 'compare "$DETS" "${DETS}_check"\n',
           'write_manifest "$MAN" "$DETS"\n', "run_arm $R/lk_A "]
    idx = [s.index(x) for x in seq]
    assert idx == sorted(idx)
    wm = _fn("write_manifest")
    assert 'printf \'%s\\n\' "$new" > "$man.tmp"' in wm and 'mv "$man.tmp" "$man"' in wm
    assert not re.search(r'> "\$man"\n', wm) and "exit 7" in wm
    assert "LM=mobilenet_v3_large_fpn" in s
    assert "MAN=$MDIR/d27_caltech_rtdetr.sha256; LMAN=$MDIR/d27_caltech_light.sha256" in s
    assert "DETS=runs/dets_rtdetr/caltech; LDETS=runs/dets_light/caltech" in s and "MDIR=data_manifest" in s
    assert "exit 3" in _fn("compare") and "exit 8" in _fn("model_check")
    code = _code()
    resume = code.index('if [ -f "$m" ] && [ "${D27_RESUME:-}" != 1 ]; then')
    assert code.index("git status --porcelain -- sdb configs scripts") < resume < code.index('[ -f "$VIDEOS" ]')
    assert re.search(r"exit 7", code[resume:resume + 300])


def test_arms_and_arguments():
    s = _src()
    arms = [m.group(1) for m in re.finditer(r"^run_arm \$R/(\w+) ", s, re.M)]
    assert arms == ["lk_A", "lk_B", "d10_A", "d10_B"]
    assert re.findall(r"^run_arm \$R/lk_\w (\S+) \$\(\(N \* 41\)\) --tracker lk "
                      r"--schedules every stride4 stride8 stride12 stride16$", s, re.M) == \
        ["$LK", "$C/d27_caltech_lk_B.csv"]
    assert re.findall(r"^run_arm \$R/d10_\w (\S+) \$\(\(N \* 12\)\) \$D10ARGS$", s, re.M) == \
        ["$D10", "$C/d27_caltech_d10_B.csv"]
    assert ('D10ARGS="--tracker light --light-dets $LDETS --carrier-config configs/d10_attempt01.json '
            '--schedules stride12"') in s
    assert "LK=$RES/d27_caltech_lk.csv; D10=$RES/d27_caltech_d10.csv" in s and "RES=results" in s
    assert "R=runs/d27_caltech;" in s and '[ "$N" -eq 40 ]' in s
    fn = _fn("run_arm")
    for tok in ("$TS $PY -m sdb.run_schedules", "--workers 4", '--dets "$DETS"', '--det-score "$PIN"',
                '--eval-frames "$KF"', '--eval-gt "$DATA"', '--data "$DATA"', "--seqs $SEQS", "$(resume_flag"):
        assert tok in fn, tok
    assert "DATA=data/caltech\n" in s and "KF=$DATA/keyframes.json" in s
    assert 'TS="taskset -c 0-6,8-11"' in s and "$TS $PY -m sdb.detect" in _fn("build_cache")
    ab = [m.start() for m in re.finditer(r"^scripts/ab_check\.sh", s, re.M)]
    assert len(ab) == 2 and s.index("run_arm $R/lk_B") < ab[0] < s.index("run_arm $R/d10_A")
    assert s.index("run_arm $R/d10_B") < ab[1]
    code = _code()
    assert "sdb.gate_stats import _d27_gt_manifest" in code and "HOTA" not in code
    assert not re.search(r"-m sdb\.gate_stats|d27_gate\(", code)   # no gate value is computed
    for k in ("det_score", "dets_sha256", "light_dets_sha256", "eval_frames_sha256", "eval_gt_sha256",
              "carrier_config_sha256", "exit 6"):
        assert k in s, k


def test_env_only_pin_resume_smoke():
    s = _src()
    assert set(re.findall(r"\$\{?(D27_[A-Z_]+)", s)) == {"D27_RESUME", "D27_SMOKE"}
    assert "${PIN:-}" in s
    assert not re.search(r"--force|SKIP|OVERRIDE|--limit|LIMIT|SEQS=\$\{", _code())


def test_smoke_paths_static():
    s = _src()
    assert "VIDEOS=runs/scratch/cal_smoke_videos.txt" in s and "DATA=runs/scratch/cal_smoke\n" in s
    assert "R=runs/scratch/d27_smoke; RES=$R/results; MDIR=$R" in s
    assert "DETS=$R/dets_rtdetr/caltech; LDETS=$R/dets_light/caltech" in s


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
if [[ "$all" == *research/diagnostics/pp22_frames_sha256.py* ]]; then exec "$REALPY" "$@"; fi
if [ "$mod" = sdb.caltech ]; then echo "VERIFY" >> "$FAKELOG"; [ "${FAKEVERIFYBAD:-}" = 1 ] && exit 1; exit 0; fi
if [ "$mod" = sdb.detect ]; then for q in $FAKESEQS; do echo "$out $q" > "$out/$q.npz"; done; fi
if [ "$mod" = sdb.compare_dets ]; then [ "${FAKECMPBAD:-}" = 1 ] && exit 1; fi
if [ "$mod" = sdb.run_schedules ]; then
  echo "RUN_SCHEDULES" >> "$FAKELOG"
  [ "${FAKERUN:-}" = 1 ] || exit 1
  exec "$REALPY" "$FAKERS" "$@"
fi
exit 0
"""

FAKE_RS = r"""
import hashlib, json, os, subprocess, sys
from pathlib import Path
a, opt = sys.argv[sys.argv.index("sdb.run_schedules") + 1:], {}
key = None
for x in a:
    if x.startswith("--"):
        key = x[2:]; opt.setdefault(key, [])
    else:
        opt[key].append(x)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
seqs = opt["seqs"]
ph = {"every": 1, "stride4": 4, "stride8": 8, "stride12": 12, "stride16": 16}
n = sum(ph[s] for s in opt["schedules"]) * len(seqs)
out = Path(opt["out"][0]); runs = Path(opt["runs"][0])
runs.mkdir(parents=True, exist_ok=True); (runs / "x.txt").write_text("same\n")
out.write_text("h\n" + "".join("r\n" for _ in range(n)))
m = {"tracker": opt["tracker"][0], "det_score": float(opt["det-score"][0]),
     "dets_sha256": {q: sha(f"{opt['dets'][0]}/{q}.npz") for q in seqs},
     "eval_frames_sha256": sha(opt["eval-frames"][0]),
     "eval_gt_sha256": {q: sha(f"{opt['eval-gt'][0]}/{q}/gt/gt.txt") for q in seqs}}
if "light-dets" in opt:
    m["carrier_config_sha256"] = sha(opt["carrier-config"][0])
    m["light_dets_sha256"] = {q: sha(f"{opt['light-dets'][0]}/{q}.npz") for q in seqs}
m["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
bad = os.environ.get("FAKEMETABAD")
if bad == "git_commit_all":   # both arms at one commit, but not the HEAD the script started at
    m["git_commit"] = "1" * 40
elif bad == "lk_eval_gt" and m["tracker"] == "lk":
    m["eval_gt_sha256"] = {q: "0" * 64 for q in seqs}
elif bad == "lk_eval_gt_null" and m["tracker"] == "lk":
    m["eval_gt_sha256"] = None
elif bad and not bad.startswith("lk_") and m["tracker"] == "light":
    m[bad] = "0" * 64
Path(str(out) + ".meta.json").write_text(json.dumps(m))
"""


def _git(t, *a):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=t, check=True,
                          capture_output=True, text=True).stdout


def _prep(t, data, seqs):
    """Frames, GT, seqinfo.ini and keyframes.json as sdb.caltech prepare writes them (stand-ins)."""
    for q in seqs:
        (t / data / q / "img1").mkdir(parents=True, exist_ok=True)
        (t / data / q / "img1/00000001.jpg").write_bytes(b"j")
        (t / data / q / "gt").mkdir(parents=True, exist_ok=True)
        (t / data / q / "gt/gt.txt").write_text(f"1,1,1,1,2,2,1,1,1\n1,{q[-2:]},1,1,9,9,1,1,1\n")
        (t / data / q / "seqinfo.ini").write_text(f"[Sequence]\nname={q}\nseqLength=1\n")
    (t / data / "keyframes.json").write_text(json.dumps({q: [1] for q in sorted(seqs)}))


def _gtman(t, seqs):
    files = [f"data/caltech/{q}/gt/gt.txt" for q in sorted(seqs)] + ["data/caltech/keyframes.json"]
    (t / "data_manifest/d27_caltech_gt.sha256").write_text("".join(
        f"{hashlib.sha256((t / f).read_bytes()).hexdigest()}  {f}\n" for f in files))


def _framesman(t, videos, data):
    """The frames manifest as research/diagnostics/pp22_frames_sha256.py prints it for the fixture tree."""
    return subprocess.run([str(REALPY), "research/diagnostics/pp22_frames_sha256.py", videos, data], cwd=t,
                          check=True, capture_output=True, text=True).stdout


def _fixture(t, ledger=HEADS, gates=None, seqs=SEQS, smoke=False, sample=True, gtman=True, shifts=True,
             frames=True):
    gates = {g: "0.6" for g in ("G-0062", "G-0063", "G-0064")} if gates is None else gates
    (t / "scripts").mkdir(parents=True)
    shutil.copy(RUN, t / "scripts/d27_caltech.sh")
    shutil.copy(ROOT / "scripts/ab_check.sh", t / "scripts/ab_check.sh")
    (t / "sdb").mkdir()
    for f in ("__init__.py", "gate_stats.py"):   # the GT-manifest structure check imports sdb.gate_stats
        shutil.copy(ROOT / "sdb" / f, t / "sdb" / f)
    (t / "research/gates").mkdir(parents=True)
    (t / "research/diagnostics").mkdir(parents=True)
    shutil.copy(ROOT / "research/diagnostics/pp22_frames_sha256.py", t / "research/diagnostics")
    (t / "research/LEDGER.md").write_text(ledger)
    for g, v in gates.items():
        (t / f"research/gates/{g}.toml").write_text(GATE.format(g=g, t=v))
    (t / "configs").mkdir()
    (t / "configs/d10_attempt01.json").write_text('{"carrier": "light"}\n')
    (t / "data_manifest").mkdir()
    if sample:
        (t / "data_manifest/d27_caltech_videos.txt").write_text("".join(q + "\n" for q in reversed(seqs)))
    if smoke:
        _prep(t, "runs/scratch/cal_smoke", SMOKE)
        (t / "runs/scratch/cal_smoke_videos.txt").write_text("".join(q + "\n" for q in reversed(SMOKE)))
        if shifts:
            (t / "runs/scratch/cal_smoke_shifts.txt").write_text("".join(
                f"{q} {int(q[1:3] in ('00', '01', '02', '06', '08'))}\n" for q in reversed(SMOKE)))
    else:
        _prep(t, "data/caltech", seqs)
        if gtman:
            _gtman(t, seqs)
        if shifts:
            (t / "data_manifest/d27_caltech_shifts.txt").write_text("".join(
                f"{q} {int(q[1:3] in ('00', '01', '02', '06', '08'))}\n" for q in reversed(seqs)))
        if frames and sample:
            (t / "data_manifest/d27_caltech_frames.sha256").write_text(
                _framesman(t, "data_manifest/d27_caltech_videos.txt", "data/caltech"))
    (t / ".gitignore").write_text("data/\nruns/\nresults/\nfake.log\n__pycache__/\n")
    fake = t / ".venv/bin"
    fake.mkdir(parents=True)
    (fake / "python").write_text(FAKE_PY)
    (fake / "python").chmod(0o755)
    (t / "fake_rs.py").write_text(FAKE_RS)
    _git(t, "init", "-q")
    _git(t, "add", "-A")
    _git(t, "commit", "-q", "--allow-empty", "-m", "fixture")


def _run(t, env, seqs=SEQS):
    log = t / "fake.log"
    p = subprocess.run(["bash", "scripts/d27_caltech.sh"], cwd=t, capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin", "FAKELOG": str(log), "FAKESEQS": " ".join(seqs),
                            "REALPY": str(REALPY), "FAKERS": str(t / "fake_rs.py"), "HOME": str(t), **env})
    return p.returncode, p.stdout + p.stderr, (log.read_text() if log.exists() else "")


def _made(t):
    out = []
    for p in t.rglob("*"):
        r = p.relative_to(t)
        if ".git" in r.parts or "__pycache__" in r.parts or r.parts[0] in ("data", "scripts", "research", "configs",
                                                                           ".venv", "sdb"):
            continue
        if str(r).startswith("runs/scratch/cal_smoke") or r.name in ("fake.log", "fake_rs.py", ".gitignore",
                                                                     "d27_caltech_videos.txt",
                                                                     "d27_caltech_gt.sha256",
                                                                     "d27_caltech_shifts.txt",
                                                                     "d27_caltech_frames.sha256"):
            continue
        if p.is_file():
            out.append(str(r))
    return sorted(out)


def _calls(log):
    return [l for l in log.splitlines() if l.startswith(("PY", "RUN", "MODEL")) and "_d27_gt_manifest" not in l
            and "sdb.caltech verify" not in l and "pp22_frames_sha256.py" not in l]


def test_dry_refuses_without_each_gate_heading(tmp_path):
    for i, g in enumerate(("G-0062", "G-0063", "G-0064")):
        t = tmp_path / str(i)
        _fixture(t, ledger="".join(l + "\n" for l in HEADS.splitlines() if g not in l))
        rc, out, log = _run(t, {"PIN": "0.6"})
        assert rc == 5 and f"Gate-committed · {g}" in out and log == "" and _made(t) == []


def test_dry_refuses_uncommitted_heading(tmp_path):
    _fixture(tmp_path, ledger="".join(l + "\n" for l in HEADS.splitlines() if "G-0064" not in l))
    (tmp_path / "research/LEDGER.md").write_text(HEADS)
    rc, out, log = _run(tmp_path, {"PIN": "0.6"})
    assert rc == 5 and "G-0064" in out and log == ""
    _git(tmp_path, "add", "research/LEDGER.md")
    rc, out, log = _run(tmp_path, {"PIN": "0.6"})
    assert rc == 5 and log == ""


def test_dry_refuses_on_pin_problems(tmp_path):
    cases = [({}, None), ({"PIN": ""}, None), ({"PIN": "0.5"}, None), ({"PIN": "0.60"}, None),
             ({"PIN": "0.6"}, {"G-0062": "0.6", "G-0063": "0.6", "G-0064": "0.5"}),
             ({"PIN": "0.6"}, {"G-0062": "0.6", "G-0063": "0.6"}),
             ({"PIN": "0.6"}, {"G-0062": "0.65", "G-0063": "0.6", "G-0064": "0.6"})]
    for i, (env, gates) in enumerate(cases):
        t = tmp_path / str(i)
        _fixture(t, gates=gates)
        rc, out, log = _run(t, env)
        assert rc == 5 and "refusing" in out and log == "" and _made(t) == [], (env, gates, out)
    t = tmp_path / "two"
    _fixture(t)
    with open(t / "research/gates/G-0063.toml", "a") as fh:
        fh.write('comparison = "--det-score 0.7"\n')
    _git(t, "commit", "-qam", "two thresholds")
    rc, out, log = _run(t, {"PIN": "0.6"})
    assert rc == 5 and log == ""


def test_dry_refuses_modified_or_untracked_gate_file(tmp_path):
    t = tmp_path / "mod"
    _fixture(t)
    with open(t / "research/gates/G-0062.toml", "a") as fh:
        fh.write("# note\n")
    rc, out, log = _run(t, {"PIN": "0.6"})
    assert rc == 5 and log == ""
    t = tmp_path / "untracked"
    _fixture(t)
    _git(t, "rm", "-q", "--cached", "research/gates/G-0063.toml")
    _git(t, "commit", "-q", "-m", "untrack")
    rc, out, log = _run(t, {"PIN": "0.6"})
    assert rc == 5 and log == ""


def test_dry_refuses_uncommitted_or_changed_videos_list(tmp_path):
    t = tmp_path / "changed"
    _fixture(t)
    (t / "data_manifest/d27_caltech_videos.txt").write_text("".join(q + "\n" for q in SEQS))   # reordered
    rc, out, log = _run(t, {"PIN": "0.6"})
    assert rc == 5 and "d27_caltech_videos.txt" in out and log == ""
    t = tmp_path / "missing"
    _fixture(t, sample=False)
    rc, out, log = _run(t, {"PIN": "0.6"})
    assert rc == 5 and log == ""


def test_dry_refuses_on_dirty_sdb_configs_scripts(tmp_path):
    for i, (path, body) in enumerate((("sdb/x.py", "x = 1\n"), ("configs/d10_attempt01.json", "{}\n"),
                                      ("scripts/new.sh", "echo\n"), ("scripts/d27_caltech.sh", None))):
        t = tmp_path / str(i)
        _fixture(t)
        p = t / path
        p.parent.mkdir(parents=True, exist_ok=True)
        if body is None:
            with open(p, "a") as fh:
                fh.write("# edited\n")
        else:
            p.write_text(body)
        rc, out, log = _run(t, {"PIN": "0.6"})
        assert rc == 5 and "dirty" in out and log == "", path


def test_refuses_existing_manifest_without_resume(tmp_path):
    for i, name in enumerate(("d27_caltech_light.sha256", "d27_caltech_rtdetr.sha256")):
        t = tmp_path / str(i)
        _fixture(t)
        (t / "data_manifest" / name).write_text("anything\n")
        for v in (None, "", "0", "yes"):
            rc, out, log = _run(t, {"PIN": "0.6"} if v is None else {"PIN": "0.6", "D27_RESUME": v})
            assert rc == 7 and "D27_RESUME=1" in out and log == "" and not (t / "runs").exists(), (name, v)
        assert (t / "data_manifest" / name).read_text() == "anything\n"


def test_exit_4_on_bad_list_or_missing_data(tmp_path):
    t = tmp_path / "39"
    _fixture(t, seqs=SEQS[:-1])
    rc, out, log = _run(t, {"PIN": "0.6"}, SEQS[:-1])
    assert rc == 4 and "need 40" in out and log == ""
    t = tmp_path / "dup"
    _fixture(t, seqs=SEQS[:-1] + [SEQS[0]])
    rc, out, log = _run(t, {"PIN": "0.6"})
    assert rc == 4 and "repeated" in out and log == ""
    t = tmp_path / "badname"
    _fixture(t, seqs=SEQS[:-1] + ["c99_V0399"])
    rc, out, log = _run(t, {"PIN": "0.6"})
    assert rc == 4 and "c99_V0399" in out and log == ""
    for name, rel in (("noimg", f"data/caltech/{SEQS[7]}/img1"), ("nogt", f"data/caltech/{SEQS[3]}/gt/gt.txt"),
                      ("noini", f"data/caltech/{SEQS[4]}/seqinfo.ini"), ("nokf", "data/caltech/keyframes.json")):
        t = tmp_path / name
        _fixture(t)
        p = t / rel
        shutil.rmtree(p) if p.is_dir() else p.unlink()
        rc, out, log = _run(t, {"PIN": "0.6"})
        assert rc == 4 and rel.split("/")[-1] in out and log == "" and _made(t) == [], name


def test_modified_gt_or_keyframes_exit_4_before_any_python(tmp_path):
    for name, f in (("keyframes", "data/caltech/keyframes.json"), ("gt", f"data/caltech/{SEQS[9]}/gt/gt.txt")):
        t = tmp_path / name
        _fixture(t)
        with open(t / f, "a") as fh:
            fh.write("\n")
        rc, out, log = _run(t, {"PIN": "0.6"})
        assert rc == 4 and "d27_caltech_gt.sha256" in out and log == "" and _made(t) == [], (name, out)
    t = tmp_path / "noman"
    _fixture(t, gtman=False)
    rc, out, log = _run(t, {"PIN": "0.6"})
    assert rc == 4 and "d27_caltech_gt.sha256" in out and log == "" and _made(t) == []
    t = tmp_path / "uncommitted"   # an edit of the manifest that is not committed: refused (exit 5)
    _fixture(t)
    m = t / "data_manifest/d27_caltech_gt.sha256"
    m.write_text("".join(l + "\n" for l in m.read_text().splitlines() if "keyframes.json" not in l))
    rc, out, log = _run(t, {"PIN": "0.6"})
    assert rc == 5 and "d27_caltech_gt.sha256" in out and log == "" and _made(t) == []
    t = tmp_path / "untracked"
    _fixture(t)
    _git(t, "rm", "-q", "--cached", "data_manifest/d27_caltech_gt.sha256")
    _git(t, "commit", "-q", "-m", "untrack")
    rc, out, log = _run(t, {"PIN": "0.6"})
    assert rc == 5 and log == ""


def _bad_structure(t, how):
    """Rewrite and commit a GT manifest that still passes sha256sum -c but is not exactly 40 gt lines + 1
    keyframes.json line."""
    m = t / "data_manifest/d27_caltech_gt.sha256"
    lines = m.read_text().splitlines()
    if how == "extra_frames_line":
        f = f"data/caltech/{SEQS[0]}/img1/00000001.jpg"
        lines.append(f"{hashlib.sha256((t / f).read_bytes()).hexdigest()}  {f}")
    elif how == "extra_seqinfo_line":
        f = f"data/caltech/{SEQS[0]}/seqinfo.ini"
        lines.append(f"{hashlib.sha256((t / f).read_bytes()).hexdigest()}  {f}")
    elif how == "extra_gt_line":   # the gt of a prepared seq outside the list
        f = "data/caltech/c99_V399/gt/gt.txt"
        (t / f).parent.mkdir(parents=True)
        (t / f).write_text("1,1,1,1,2,2,1,1,1\n")
        lines.append(f"{hashlib.sha256((t / f).read_bytes()).hexdigest()}  {f}")
    elif how == "missing_gt_line":
        lines = lines[1:]
    elif how == "no_keyframes_line":
        lines = [x for x in lines if not x.endswith("keyframes.json")]
    elif how == "two_keyframes_lines":
        lines.append(lines[-1])
    elif how == "dot_paths":
        lines = [x[:66] + "./" + x[66:] for x in lines]
    m.write_text("".join(x + "\n" for x in lines))
    _git(t, "commit", "-qam", f"gt manifest {how}")
    assert subprocess.run(["sha256sum", "-c", "--quiet", str(m)], cwd=t).returncode == 0


def test_gt_manifest_structure_exit_4_before_any_cache(tmp_path):
    for how in ("extra_frames_line", "extra_seqinfo_line", "extra_gt_line", "missing_gt_line",
                "no_keyframes_line", "two_keyframes_lines", "dot_paths"):
        t = tmp_path / how
        _fixture(t)
        _bad_structure(t, how)
        rc, out, log = _run(t, {"PIN": "0.6"})
        assert rc == 4 and "d27_caltech_gt.sha256" in out and "structure" in out, (how, out)
        assert "sdb." not in log.replace("sdb.gate_stats", "") and _made(t) == [], how


def test_fake_pass_writes_both_manifests_before_first_run(tmp_path):
    _fixture(tmp_path)
    rc, out, log = _run(tmp_path, {"PIN": "0.6"})
    assert rc == 1, out   # the fake run_schedules fails on the first arm
    assert "_d27_gt_manifest" in log.splitlines()[0]   # the structure check is the first python call
    calls = _calls(log)
    seqs = " ".join(sorted(SEQS))
    assert "sdb.detect --model mobilenet_v3_large_fpn --data data/caltech" in calls[0]
    assert calls[0].endswith(f"--seqs {seqs} --out runs/dets_light/caltech")
    assert calls[1].endswith("--out runs/dets_light/caltech_check") and "--deterministic" not in calls[0] + calls[1]
    assert calls[2].startswith("PY -X faulthandler -c") and "mobilenet_v3_large_fpn" in calls[2]
    assert all(f"runs/dets_light/caltech{x}/{q}.npz" in calls[2] for x in ("", "_check") for q in SEQS)
    assert calls[3] == "MODEL_CHECK"
    assert "sdb.compare_dets runs/dets_light/caltech runs/dets_light/caltech_check --seqs" in calls[4]
    assert "sdb.detect --model rtdetr_r50vd --deterministic --data data/caltech" in calls[5]
    assert calls[5].endswith("--out runs/dets_rtdetr/caltech")
    assert calls[6].endswith("--out runs/dets_rtdetr/caltech_check")
    assert "rtdetr_r50vd" in calls[7] and calls[8] == "MODEL_CHECK"
    assert "sdb.compare_dets runs/dets_rtdetr/caltech runs/dets_rtdetr/caltech_check" in calls[9]
    rs = calls[10]
    assert "sdb.run_schedules --data data/caltech " in rs and "--det-score 0.6" in rs
    assert "--eval-frames data/caltech/keyframes.json --eval-gt data/caltech " in rs
    assert "--dets runs/dets_rtdetr/caltech" in rs and "--tracker lk" in rs and "--workers 4" in rs
    assert "--schedules every stride4 stride8 stride12 stride16 --runs runs/d27_caltech/lk_A" in rs
    for name, d in (("d27_caltech_light.sha256", "runs/dets_light/caltech"),
                    ("d27_caltech_rtdetr.sha256", "runs/dets_rtdetr/caltech")):
        man = (tmp_path / "data_manifest" / name).read_text().splitlines()
        want = [hashlib.sha256((d + " " + q + "\n").encode()).hexdigest() + f"  {d}/{q}.npz" for q in sorted(SEQS)]
        assert man == want
        assert not (tmp_path / "data_manifest" / (name + ".tmp")).exists()
    assert "c10_V100" in out and "HOTA" not in out
    # resume with the same caches accepts equal manifests; a differing one is refused before any run
    rc2, out2, _ = _run(tmp_path, {"PIN": "0.6", "D27_RESUME": "1"})
    assert rc2 == 1 and "differs" not in out2
    m = tmp_path / "data_manifest/d27_caltech_rtdetr.sha256"
    m.write_text("\n".join(m.read_text().splitlines()[1:]) + "\n")
    os.remove(tmp_path / "fake.log")
    rc3, out3, log3 = _run(tmp_path, {"PIN": "0.6", "D27_RESUME": "1"})
    assert rc3 == 7 and "differs" in out3 and "RUN_SCHEDULES" not in log3


def test_model_check_or_compare_failure_stops_before_manifest(tmp_path):
    for i, env in enumerate(({"FAKEMODELBAD": "1"}, {"FAKECMPBAD": "1"})):
        t = tmp_path / str(i)
        _fixture(t)
        rc, out, log = _run(t, {"PIN": "0.6", **env})
        assert rc == (8 if "FAKEMODELBAD" in env else 3), out
        assert "RUN_SCHEDULES" not in log and "rtdetr" not in log
        assert not (t / "data_manifest/d27_caltech_light.sha256").exists()


def test_full_fake_pass_ab_and_meta_check(tmp_path):
    _fixture(tmp_path)
    rc, out, log = _run(tmp_path, {"PIN": "0.6", "FAKERUN": "1"})
    assert rc == 0, out
    assert "d27 caltech: A == B (both arms, PIN 0.6, 40 seqs)" in out
    assert log.count("RUN_SCHEDULES") == 4
    assert len((tmp_path / "results/d27_caltech_lk.csv").read_text().splitlines()) == 1641
    assert len((tmp_path / "results/d27_caltech_d10.csv").read_text().splitlines()) == 481
    assert (tmp_path / "runs/d27_caltech/check/d27_caltech_lk_B.csv").exists()
    assert (tmp_path / "runs/d27_caltech/check/d27_caltech_d10_B.csv").exists()
    runs = [l for l in log.splitlines() if "sdb.run_schedules" in l]
    assert len(runs) == 4 and all("--eval-frames data/caltech/keyframes.json --eval-gt data/caltech " in l
                                  for l in runs)
    for bad in ("eval_frames_sha256", "eval_gt_sha256", "light_dets_sha256", "carrier_config_sha256", "git_commit",
                "git_commit_all", "lk_eval_gt", "lk_eval_gt_null"):
        t = tmp_path / bad
        _fixture(t)
        rc, out, log = _run(t, {"PIN": "0.6", "FAKERUN": "1", "FAKEMETABAD": bad})
        assert rc == 6 and "meta mismatch" in out, bad


def test_smoke_mode_paths_and_sample_overlap_refused(tmp_path):
    t = tmp_path / "ok"
    _fixture(t, smoke=True)
    rc, out, log = _run(t, {"PIN": "0.6", "D27_SMOKE": "1", "FAKERUN": "1"}, SMOKE)
    assert rc == 0, out
    assert "--data runs/scratch/cal_smoke " in log and "--out runs/scratch/d27_smoke/dets_light/caltech" in log
    assert "--out runs/scratch/d27_smoke/dets_rtdetr/caltech" in log
    assert "--eval-frames runs/scratch/cal_smoke/keyframes.json --eval-gt runs/scratch/cal_smoke " in log
    assert (t / "runs/scratch/d27_smoke/d27_caltech_rtdetr.sha256").exists()
    assert (t / "runs/scratch/d27_smoke/d27_caltech_light.sha256").exists()
    sm = (t / "runs/scratch/d27_smoke/smoke_gt.sha256").read_text().splitlines()
    assert len(sm) == 3 and sum(x.endswith("  runs/scratch/cal_smoke/keyframes.json") for x in sm) == 1
    assert len((t / "runs/scratch/d27_smoke/results/d27_caltech_lk.csv").read_text().splitlines()) == 2 * 41 + 1
    assert len((t / "runs/scratch/d27_smoke/results/d27_caltech_d10.csv").read_text().splitlines()) == 2 * 12 + 1
    assert not (t / "data_manifest/d27_caltech_rtdetr.sha256").exists() and not (t / "results").exists()
    assert "data/caltech" not in log and "2 seqs" in out
    # the smoke meta check binds eval_gt_sha256 to the smoke GT files
    t = tmp_path / "meta"
    _fixture(t, smoke=True)
    rc, out, log = _run(t, {"PIN": "0.6", "D27_SMOKE": "1", "FAKERUN": "1", "FAKEMETABAD": "lk_eval_gt"}, SMOKE)
    assert rc == 6 and "meta mismatch" in out
    t = tmp_path / "overlap"
    _fixture(t, smoke=True, seqs=SEQS[:-1] + [SMOKE[1]])
    rc, out, log = _run(t, {"PIN": "0.6", "D27_SMOKE": "1"}, SMOKE)
    assert rc == 5 and SMOKE[1] in out and log == "" and _made(t) == []
    t = tmp_path / "nolist"   # smoke still needs the committed 40 (guard)
    _fixture(t, smoke=True, sample=False)
    rc, out, log = _run(t, {"PIN": "0.6", "D27_SMOKE": "1"}, SMOKE)
    assert rc == 5 and log == ""


# ---- shift binding (final review): shifts and frames manifests, sdb.caltech verify ----

def _detect_or_cache(t, log):
    return "sdb.detect" in log or (t / "runs").exists()


def test_shift_checks_static_order():
    code = _code()
    st = code.index("from sdb.gate_stats import _d27_gt_manifest, _d27_videos")
    v = code.index("-m sdb.caltech verify")
    f = code.index("research/diagnostics/pp22_frames_sha256.py")
    first = min(code.index(x) for x in ('build_cache "$LDETS"', "build_cache() {", "HEAD0=$(git rev-parse HEAD)"))
    assert st < v < f < first
    assert re.search(r"exit 4", code[v:v + 400]) and re.search(r"exit 4", code[f:f + 400])
    s = _src()
    assert "SHIFTS=data_manifest/d27_caltech_shifts.txt" in s and "SHIFTS=runs/scratch/cal_smoke_shifts.txt" in s
    assert "FRAMESMAN=data_manifest/d27_caltech_frames.sha256" in s
    assert '--videos-dir data/raw/caltech/videos' in code


def test_shifts_or_frames_manifest_untracked_or_changed_exit_5(tmp_path):
    for i, (name, how) in enumerate((("shifts", "missing"), ("frames", "missing"), ("shifts", "untracked"),
                                      ("frames", "untracked"), ("shifts", "changed"), ("frames", "changed"))):
        t = tmp_path / str(i)
        rel = {"shifts": "data_manifest/d27_caltech_shifts.txt",
               "frames": "data_manifest/d27_caltech_frames.sha256"}[name]
        if how == "missing":
            _fixture(t, **{name: False})
        else:
            _fixture(t)
            if how == "untracked":
                _git(t, "rm", "-q", "--cached", rel)
                _git(t, "commit", "-q", "-m", "untrack")
            else:
                with open(t / rel, "a") as fh:
                    fh.write("x\n")
        rc, out, log = _run(t, {"PIN": "0.6"})
        assert rc == 5 and rel.split("/")[-1] in out and log == "" and _made(t) == [], (name, how, out)


def test_verify_failure_exit_4_before_any_cache(tmp_path):
    _fixture(tmp_path)
    rc, out, log = _run(tmp_path, {"PIN": "0.6", "FAKEVERIFYBAD": "1"})
    assert rc == 4 and "verify" in out and "VERIFY" in log
    assert not _detect_or_cache(tmp_path, log) and "pp22" not in log and _made(tmp_path) == []
    v = [l for l in log.splitlines() if "sdb.caltech verify" in l]
    assert v == ["PY -X faulthandler -m sdb.caltech verify --videos data_manifest/d27_caltech_videos.txt "
                 "--shifts data_manifest/d27_caltech_shifts.txt --data data/caltech "
                 "--videos-dir data/raw/caltech/videos"]


def test_frames_mismatch_exit_4_before_any_cache(tmp_path):
    for how in ("frame_changed", "frame_added", "manifest_line_order"):
        t = tmp_path / how
        _fixture(t)
        if how == "frame_changed":
            (t / f"data/caltech/{SEQS[5]}/img1/00000001.jpg").write_bytes(b"k")
        elif how == "frame_added":
            (t / f"data/caltech/{SEQS[5]}/img1/00000002.jpg").write_bytes(b"j")
        else:
            m = t / "data_manifest/d27_caltech_frames.sha256"
            lines = m.read_text().splitlines()
            m.write_text("\n".join(lines[1:] + lines[:1]) + "\n")
            _git(t, "commit", "-qam", "reordered frames manifest")
        rc, out, log = _run(t, {"PIN": "0.6"})
        assert rc == 4 and "d27_caltech_frames.sha256" in out, (how, out)
        assert "VERIFY" in log and not _detect_or_cache(t, log) and _made(t) == [], how


def test_smoke_verify_runs_on_smoke_shifts(tmp_path):
    t = tmp_path / "bad"
    _fixture(t, smoke=True)
    rc, out, log = _run(t, {"PIN": "0.6", "D27_SMOKE": "1", "FAKEVERIFYBAD": "1"}, SMOKE)
    assert rc == 4 and "verify" in out and "sdb.detect" not in log, out
    assert not (t / "runs/scratch/d27_smoke/dets_light").exists()
    v = [l for l in log.splitlines() if "sdb.caltech verify" in l]
    assert v == ["PY -X faulthandler -m sdb.caltech verify --videos runs/scratch/cal_smoke_videos.txt "
                 "--shifts runs/scratch/cal_smoke_shifts.txt --data runs/scratch/cal_smoke "
                 "--videos-dir data/raw/caltech/videos"]
    assert "pp22" not in log
    t = tmp_path / "noshifts"
    _fixture(t, smoke=True, shifts=False)
    rc, out, log = _run(t, {"PIN": "0.6", "D27_SMOKE": "1"}, SMOKE)
    assert rc == 4 and "cal_smoke_shifts.txt" in out and "sdb.detect" not in log


def test_happy_path_runs_verify_and_frames_check(tmp_path):
    _fixture(tmp_path)
    rc, out, log = _run(tmp_path, {"PIN": "0.6", "FAKERUN": "1"})
    assert rc == 0, out
    lines = log.splitlines()
    iv = next(i for i, l in enumerate(lines) if "sdb.caltech verify" in l)
    ip = next(i for i, l in enumerate(lines) if "pp22_frames_sha256.py" in l)
    idet = next(i for i, l in enumerate(lines) if "sdb.detect" in l)
    assert "_d27_gt_manifest" in lines[0] and 0 < iv < ip < idet
    assert lines[ip].endswith("research/diagnostics/pp22_frames_sha256.py data_manifest/d27_caltech_videos.txt "
                              "data/caltech")
