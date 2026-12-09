"""Static and fixture checks of scripts/d23_dev.sh (D23 dev sweep, DanceTrack train1) and scripts/d23_train2.sh
(D23 gate run, DanceTrack train2). The real scripts are never run on real data here: guards and shell
functions run in temporary fixture repositories with a fake .venv/bin/python."""
import hashlib
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "scripts/d23_dev.sh"
RUN = ROOT / "scripts/d23_train2.sh"
T2 = [f"dancetrack{n}" for n in (
    "0052", "0053", "0055", "0057", "0061", "0062", "0066", "0068", "0069", "0072", "0074", "0075", "0080",
    "0082", "0083", "0086", "0087", "0096", "0098", "0099")]
T1 = [f"dancetrack{n}" for n in (
    "0001", "0002", "0006", "0008", "0012", "0015", "0016", "0020", "0023", "0024", "0027", "0029", "0032",
    "0033", "0037", "0039", "0044", "0045", "0049", "0051")]
HEADS = "".join(f"## 2026-12-09 · Gate-committed · {g}: x\n" for g in ("G-0050", "G-0051", "G-0052"))
GATE = 'id = "{g}"\nmetric = "python -m sdb.gate_stats {g} ... --det-score {t} (pinned)."\n'


def _src(p):
    return p.read_text()


def _code(p):
    return "\n".join(l for l in _src(p).splitlines() if not l.lstrip().startswith("#"))


def _fn(name, p):
    m = re.search(rf"^{name}\(\) \{{.*?^\}}\n", _src(p), re.S | re.M)
    assert m, name
    return m.group(0)


def test_scripts_exist_and_are_executable():
    for p in (DEV, RUN):
        assert p.is_file() and p.stat().st_mode & 0o111
        assert _src(p).startswith("#!/usr/bin/env bash\n") and "set -euo pipefail" in _src(p)


# ---- d23_dev.sh ----

def test_dev_guard_before_any_data_access():
    s, code = _src(DEV), _code(DEV)
    assert 'grep -qE "^## .*Direction-opened · D23:" research/LEDGER.md' in s
    gi = code.index("Direction-opened · D23:")
    assert re.search(r"exit 5", code[gi:gi + 300])
    ci = code.index("git status --porcelain -- sdb configs scripts")
    assert "git diff --quiet HEAD -- sdb configs scripts" in s and re.search(r"exit 5", code[ci:ci + 200])
    for tok in ("data/dancetrack", "mkdir", "sha256sum", "sdb.", "rm "):
        assert code.index(tok) > ci, tok
    assert "train2" not in code


def test_dev_caches_rtdetr_deterministic_ab_compare_and_sha_lines():
    s = _src(DEV)
    assert "--model rtdetr_r50vd" in s and "--deterministic" in s
    assert "DETS=runs/dets_rtdetr/train1" in s and '"${DETS}_check"' in s
    assert re.search(r"build_cache \"\$DETS\"\nbuild_cache \"\$\{DETS\}_check\"\n"
                     r"model_check \"\$DETS\" \"\$\{DETS\}_check\"\n", s)
    cmp_i = s.index('-m sdb.compare_dets "$DETS" "${DETS}_check" --seqs $SEQS')
    assert s.index('model_check "$DETS" "${DETS}_check"') < cmp_i
    assert re.search(r"exit 3", s[cmp_i:cmp_i + 200])
    sha_i = s.index('for q in $SEQS; do sha256sum "$DETS/$q.npz"; done')
    assert cmp_i < sha_i < s.index("for T in $THRESHOLDS")
    assert 'THRESHOLDS="0.3 0.4 0.5 0.6 0.7"' in s


def test_dev_sweep_arms_rows_meta_and_ab():
    s = _src(DEV)
    assert 'OUT=$RES/d23_dev_every_t$T.csv' in s and "RES=results" in s
    assert re.search(r'run_arm "\$R/every_t\$\{T\}_A" "\$OUT" "\$T"\n\s*run_arm "\$R/every_t\$\{T\}_B" "\$OB" "\$T"', s)
    assert 'scripts/ab_check.sh "$OUT" "$OB" "$R/every_t${T}_A" "$R/every_t${T}_B"' in s
    fn = _fn("run_arm", DEV)
    assert 'TS="taskset -c 0-6,8-11"' in s and "$TS $PY -m sdb.detect" in _fn("build_cache", DEV)
    for tok in ("$TS $PY -m sdb.run_schedules", "--workers 4", "--tracker lk", "--schedules every", '--det-score "$3"',
                '--dets "$DETS"', '--data "$DATA"', "--seqs $SEQS", "$(resume_flag"):
        assert tok in fn, tok
    assert re.search(r'-eq "\$ROWS"', fn) and "ROWS=20" in s
    assert "det_score" in s and "dets_sha256" in s and "exit 6" in s
    assert "sdb.gate_stats" not in _code(DEV) and "HOTA" not in _code(DEV)


def test_dev_env_overrides_only_resume_and_smoke():
    s = _src(DEV)
    env = set(re.findall(r"\$\{?(D23_[A-Z_]+)", s))
    assert env == {"D23_RESUME", "D23_SMOKE"}
    assert not re.search(r"--force|SKIP|OVERRIDE|\$\{?(LIMIT|OUT_ROOT)|SEQS=\$\{", _code(DEV))
    assert 'D23_RESUME:-}" = 1' in s and "fingerprint.json" in s


def test_dev_smoke_settings():
    s = _src(DEV)
    m = re.search(r'if \[ "\$\{D23_SMOKE:-\}" = 1 \]; then\n(.*?)\nelse\n', s, re.S)
    assert m
    sm = m.group(1)
    assert 'SEQS="dancetrack0016 dancetrack0027"' in sm and "R=runs/scratch/d23_smoke" in sm
    assert 'LIM="--limit 50"' in sm and "ROWS=2" in sm and "RES=$R/results" in sm
    assert "DETS=$R/dets_rtdetr/train1" in sm and "DATA=$R/data/train1" in sm
    assert "smoke_data" in sm


def _git(tmp_path, *a):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=tmp_path, check=True,
                          capture_output=True, text=True).stdout


def _git_repo(tmp_path):
    """Everything in the fixture is committed (the guards read the committed Ledger and gate files)."""
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "--allow-empty", "-m", "fixture")


FAKE_PY = r"""#!/bin/bash
all="$*"; echo "PY ${all//$'\n'/ }" >> "$FAKELOG"
mod=""; out=""; prev=""; code=""
for a in "$@"; do
  [ "$prev" = -m ] && mod=$a
  [ "$prev" = -c ] && code=$a
  [ "$prev" = --out ] && out=$a
  prev=$a
done
if [[ "$code" == *rtdetr_r50vd* ]]; then
  echo "MODEL_CHECK" >> "$FAKELOG"; [ "${FAKEMODELBAD:-}" = 1 ] && exit 1
fi
if [ "$mod" = sdb.detect ]; then for q in $FAKESEQS; do echo "$out $q" > "$out/$q.npz"; done; fi
if [ "$mod" = sdb.run_schedules ]; then echo "RUN_SCHEDULES" >> "$FAKELOG"; exit 1; fi
exit 0
"""


def _fixture(tmp_path, script, ledger, seqs, split, gates=None):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / script.name).write_text(_src(script))
    (tmp_path / "research/gates").mkdir(parents=True)
    (tmp_path / "research/LEDGER.md").write_text(ledger)
    for g, t in (gates or {}).items():
        (tmp_path / f"research/gates/{g}.toml").write_text(GATE.format(g=g, t=t))
    for q in seqs:
        (tmp_path / f"data/dancetrack/{split}/{q}/img1").mkdir(parents=True)
    fake = tmp_path / ".venv/bin"
    fake.mkdir(parents=True)
    (fake / "python").write_text(FAKE_PY)
    (fake / "python").chmod(0o755)
    _git_repo(tmp_path)


def _run(tmp_path, script, env, seqs):
    log = tmp_path / "fake.log"
    p = subprocess.run(["bash", f"scripts/{script.name}"], cwd=tmp_path, capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin", "FAKELOG": str(log), "FAKESEQS": " ".join(seqs),
                            "HOME": str(tmp_path), **env})
    return p.returncode, p.stdout + p.stderr, (log.read_text() if log.exists() else "")


def _made(tmp_path):
    return sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*")
                  if ".git" not in p.parts and p.relative_to(tmp_path).parts[0] in ("runs", "results")
                  or str(p.relative_to(tmp_path)).startswith("data_manifest"))


def test_dev_refuses_without_direction_heading(tmp_path):
    _fixture(tmp_path, DEV, "## 2026-12-08 · Ruling · D23\n", T1, "train1")
    rc, out, log = _run(tmp_path, DEV, {}, T1)
    assert rc == 5 and "Direction-opened" in out and log == "" and _made(tmp_path) == []


def test_dev_full_run_order_on_fixture(tmp_path):
    _fixture(tmp_path, DEV, "## 2026-12-08 · Direction-opened · D23: x\n", T1, "train1")
    rc, out, log = _run(tmp_path, DEV, {}, T1)
    assert rc == 1   # the fake run_schedules fails on the first arm
    calls = [l for l in log.splitlines() if l.startswith("PY")]
    assert "sdb.detect" in calls[0] and "--out runs/dets_rtdetr/train1 " in calls[0] + " "
    assert "sdb.detect" in calls[1] and "--out runs/dets_rtdetr/train1_check" in calls[1]
    for c in calls[:2]:
        assert "--model rtdetr_r50vd" in c and "--deterministic" in c and "--data data/dancetrack/train1" in c
        assert "--limit" not in c and " ".join(T1) in c
    assert "-c " in calls[2] and "rtdetr_r50vd" in calls[2]   # model check of the A and B caches
    assert all(f"runs/dets_rtdetr/train1{x}/{q}.npz" in calls[2] for x in ("", "_check") for q in T1)
    assert "sdb.compare_dets runs/dets_rtdetr/train1 runs/dets_rtdetr/train1_check" in calls[3]
    assert "sdb.run_schedules" in calls[4] and "--det-score 0.3" in calls[4] and "--schedules every" in calls[4]
    assert "--dets runs/dets_rtdetr/train1" in calls[4] and "--runs runs/d23_dev/every_t0.3_A" in calls[4]
    want = hashlib.sha256(f"runs/dets_rtdetr/train1 {T1[0]}\n".encode()).hexdigest()
    assert f"{want}  runs/dets_rtdetr/train1/{T1[0]}.npz" in out
    assert "train2" not in log


def test_dev_resume_keeps_caches_and_fresh_run_clears_named_ones(tmp_path):
    _fixture(tmp_path, DEV, "## 2026-12-08 · Direction-opened · D23: x\n", T1, "train1")
    d = tmp_path / "runs/dets_rtdetr/train1"
    d.mkdir(parents=True)
    (d / f"{T1[0]}.npz").write_text("old")
    (d / "other.npz").write_text("keep")
    fn = _fn("build_cache", DEV)
    for resume, kept in (("1", True), ("", False)):
        (d / f"{T1[0]}.npz").write_text("old")
        p = subprocess.run(["bash", "-c", f'set -euo pipefail; SEQS="{" ".join(T1)}"; TS=""; PY=true; LIM=""; '
                            f'SRC=x\n{fn}build_cache runs/dets_rtdetr/train1'],
                           cwd=tmp_path, capture_output=True, text=True, env={"PATH": "/usr/bin:/bin",
                                                                            "D23_RESUME": resume})
        assert p.returncode == 0, p.stderr
        assert (d / f"{T1[0]}.npz").exists() == kept and (d / "other.npz").exists()


def test_dev_smoke_data_truncates_frames_gt_and_seqinfo(tmp_path):
    src = tmp_path / "data/dancetrack/train1/dancetrack0016"
    (src / "img1").mkdir(parents=True)
    (src / "gt").mkdir()
    for i in range(1, 61):
        (src / f"img1/{i:08d}.jpg").write_bytes(b"j%d" % i)
    (src / "gt/gt.txt").write_text("".join(f"{f},1,1,1,2,2,1,1,1\n" for f in (1, 2, 49, 50, 51, 60)))
    (src / "seqinfo.ini").write_text("[Sequence]\nname=dancetrack0016\nseqLength=60\nimExt=.jpg\n")
    fn = _fn("smoke_data", DEV)
    p = subprocess.run(["bash", "-c", f"set -euo pipefail; SEQS=dancetrack0016; SRC=data/dancetrack/train1; "
                        f"DATA=runs/scratch/d23_smoke/data/train1\n{fn}smoke_data"],
                       cwd=tmp_path, capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
    assert p.returncode == 0, p.stderr
    out = tmp_path / "runs/scratch/d23_smoke/data/train1/dancetrack0016"
    imgs = sorted((out / "img1").iterdir())
    assert [x.name for x in imgs] == [f"{i:08d}.jpg" for i in range(1, 51)]
    assert all(x.is_symlink() and x.read_bytes() == b"j%d" % i for i, x in enumerate(imgs, 1))
    assert [l.split(",")[0] for l in (out / "gt/gt.txt").read_text().splitlines()] == ["1", "2", "49", "50"]
    assert "seqLength=50\n" in (out / "seqinfo.ini").read_text() and "seqLength=60" not in (out / "seqinfo.ini").read_text()
    assert len(list((src / "img1").iterdir())) == 60   # source untouched


# ---- d23_train2.sh ----

def test_run_guards_before_any_data_access():
    s, code = _src(RUN), _code(RUN)
    assert "for g in G-0050 G-0051 G-0052; do" in s and "git show HEAD:research/LEDGER.md" in code
    assert not re.search(r"(grep|cat|<)[^\n]* research/LEDGER\.md", code)   # never the working-tree Ledger
    gi = code.index("Gate-committed")
    assert re.search(r"exit 5", code[gi:gi + 300])
    ti = code.index("git ls-files --error-unmatch")
    assert re.search(r"git diff --quiet HEAD -- \$GATES", code) and re.search(r"exit 5", code[ti:ti + 400])
    pin = code.index('grep -qF -- "--det-score $PIN"')
    assert gi < ti < pin and re.search(r"exit 5", code[pin:pin + 300])
    assert 'git show "HEAD:$f"' in code and 'f=research/gates/$g.toml' in s and "0.3|0.4|0.5|0.6|0.7)" in s
    assert not re.search(r'grep[^\n]*"\$f"', code)   # the PIN grep reads HEAD's file, not the working tree
    ci = code.index("git status --porcelain -- sdb configs scripts")
    assert "git diff --quiet HEAD -- sdb configs scripts" in s
    for tok in ("data/dancetrack/train2", "mkdir", "sha256sum", "sdb.", "rm "):
        assert code.index(tok) > max(pin, ci), tok
    assert "train1" not in code


def test_run_order_light_check_caches_manifest_then_runs():
    s = _src(RUN)
    light = s.index("manifest_check data_manifest/README.md runs/dets_light/train2 || exit $?")
    cache = s.index('build_cache "$DETS"\n')
    mc = s.index('model_check "$DETS" "${DETS}_check"\n')
    cmp_i = s.index('-m sdb.compare_dets "$DETS" "${DETS}_check" --seqs $SEQS')
    man = s.index('printf \'%s\\n\' "$NEW" > "$MAN.tmp"')
    mv = s.index('mv "$MAN.tmp" "$MAN"')   # atomic: the manifest is never half written
    first_run = s.index("run_arm runs/d23_train2/")
    assert light < cache < mc < cmp_i < man < mv < first_run
    assert not re.search(r'> "\$MAN"', s)
    code = _code(RUN)
    resume = code.index('if [ -f "$MAN" ] && [ "${D23_RESUME:-}" != 1 ]; then')
    assert code.index("git status --porcelain -- sdb configs scripts") < resume < code.index("data/dancetrack")
    assert re.search(r"exit 7", code[resume:resume + 400]) and "D23_RESUME=1" in code[resume:resume + 400]
    assert "MAN=data_manifest/d23_train2_rtdetr.sha256" in s and "DETS=runs/dets_rtdetr/train2" in s
    assert re.search(r"exit 3", s[cmp_i:cmp_i + 200])


def test_run_arms_and_arguments():
    s = _src(RUN)
    arms = [m.group(1) for m in re.finditer(r"^run_arm runs/d23_train2/(\w+) ", s, re.M)]
    assert arms == ["lk_A", "lk_B", "d10_A", "d10_B"]
    lk = re.findall(r"^run_arm runs/d23_train2/lk_(\w) (\S+) 820 --tracker lk "
                    r"--schedules every stride4 stride8 stride12 stride16$", s, re.M)
    assert lk == [("A", "$LK"), ("B", "$C/d23_train2_lk_B.csv")]
    d10 = re.findall(r"^run_arm runs/d23_train2/d10_(\w) (\S+) 240 --tracker light "
                     r"--light-dets runs/dets_light/train2 --carrier-config configs/d10_attempt01\.json "
                     r"--schedules stride12$", s, re.M)
    assert d10 == [("A", "$D10"), ("B", "$C/d23_train2_d10_B.csv")]
    assert "LK=results/d23_train2_lk.csv; D10=results/d23_train2_d10.csv" in s
    fn = _fn("run_arm", RUN)
    assert 'TS="taskset -c 0-6,8-11"' in s and "$TS $PY -m sdb.detect" in _fn("build_cache", RUN)
    for tok in ("$TS $PY -m sdb.run_schedules", "--workers 4", '--dets "$DETS"', '--det-score "$PIN"',
                "--data data/dancetrack/train2", "--seqs $SEQS", "$(resume_flag"):
        assert tok in fn, tok
    ab = [m.start() for m in re.finditer(r"^scripts/ab_check\.sh", s, re.M)]
    assert len(ab) == 2
    assert s.index("run_arm runs/d23_train2/lk_B") < ab[0] < s.index("run_arm runs/d23_train2/d10_A")
    assert s.index("run_arm runs/d23_train2/d10_B") < ab[1]
    assert "sdb.gate_stats" not in _code(RUN) and "HOTA" not in _code(RUN)
    assert "det_score" in s and "dets_sha256" in s and "light_dets_sha256" in s and "exit 6" in s


def test_run_env_only_pin_and_resume():
    s = _src(RUN)
    env = set(re.findall(r"\$\{?(D23_[A-Z_]+)", s))
    assert env == {"D23_RESUME"}
    assert "${PIN:-}" in s
    assert not re.search(r"--force|SKIP|OVERRIDE|SMOKE|--limit|LIMIT", s)


def _t2_fixture(tmp_path, ledger=HEADS, gates=None, light=True):
    gates = {g: "0.5" for g in ("G-0050", "G-0051", "G-0052")} if gates is None else gates
    _fixture(tmp_path, RUN, ledger, T2, "train2", gates)
    if light:
        d = tmp_path / "runs/dets_light/train2"
        d.mkdir(parents=True)
        lines = []
        for q in T2:
            (d / f"{q}.npz").write_bytes(q.encode())
            lines.append(f"{hashlib.sha256(q.encode()).hexdigest()}  runs/dets_light/train2/{q}.npz")
        (tmp_path / "data_manifest").mkdir()
        (tmp_path / "data_manifest/README.md").write_text("```\n" + "\n".join(lines) + "\n```\n")


def _nothing_made(tmp_path, log):
    made = [p for p in _made(tmp_path) if not p.startswith(("runs/dets_light", "data_manifest/README.md"))
            and p not in ("runs", "data_manifest")]
    return log == "" and made == []


def test_run_dry_refuses_without_each_gate_heading(tmp_path):
    for i, g in enumerate(("G-0050", "G-0051", "G-0052")):
        t = tmp_path / str(i)
        t.mkdir()
        ledger = "".join(l + "\n" for l in HEADS.splitlines() if g not in l)
        _t2_fixture(t, ledger=ledger)
        rc, out, log = _run(t, RUN, {"PIN": "0.5"}, T2)
        assert rc == 5 and f"Gate-committed · {g}" in out and _nothing_made(t, log)


def test_run_dry_refuses_on_pin_problems(tmp_path):
    cases = [({}, None), ({"PIN": ""}, None), ({"PIN": "0.6"}, None), ({"PIN": "0.55"}, None),
             ({"PIN": "0.50"}, None), ({"PIN": "0.5"}, {"G-0050": "0.5", "G-0051": "0.5", "G-0052": "0.6"}),
             ({"PIN": "0.5"}, {"G-0050": "0.5", "G-0051": "0.5"}),
             ({"PIN": "0.5"}, {"G-0050": "0.55", "G-0051": "0.5", "G-0052": "0.5"})]
    for i, (env, gates) in enumerate(cases):
        t = tmp_path / str(i)
        t.mkdir()
        _t2_fixture(t, gates=gates)
        rc, out, log = _run(t, RUN, env, T2)
        assert rc == 5 and "refusing" in out and _nothing_made(t, log), (env, gates, out)
    t = tmp_path / "two"   # a gate file naming two different thresholds
    t.mkdir()
    _t2_fixture(t)
    with open(t / "research/gates/G-0051.toml", "a") as fh:
        fh.write('comparison = "--det-score 0.7"\n')
    rc, out, log = _run(t, RUN, {"PIN": "0.5"}, T2)
    assert rc == 5 and _nothing_made(t, log)


def test_run_dry_refuses_on_dirty_sdb(tmp_path):
    _t2_fixture(tmp_path)
    (tmp_path / "sdb").mkdir()
    (tmp_path / "sdb/x.py").write_text("x = 1\n")
    rc, out, log = _run(tmp_path, RUN, {"PIN": "0.5"}, T2)
    assert rc == 5 and "dirty" in out and _nothing_made(tmp_path, log)


def test_run_light_manifest_checked_before_any_cache(tmp_path):
    _t2_fixture(tmp_path)
    (tmp_path / "runs/dets_light/train2" / f"{T2[4]}.npz").write_bytes(b"changed")
    rc, out, log = _run(tmp_path, RUN, {"PIN": "0.5"}, T2)
    assert rc == 7 and _nothing_made(tmp_path, log) and not (tmp_path / "runs/dets_rtdetr").exists()


def test_run_fake_pass_writes_manifest_before_first_run(tmp_path):
    _t2_fixture(tmp_path)
    rc, out, log = _run(tmp_path, RUN, {"PIN": "0.5"}, T2)
    assert rc == 1, out   # the fake run_schedules fails on the first arm
    calls = [l for l in log.splitlines() if l.startswith(("PY", "RUN"))]
    assert "sdb.detect" in calls[0] and "--out runs/dets_rtdetr/train2 " in calls[0] + " "
    assert "sdb.detect" in calls[1] and "--out runs/dets_rtdetr/train2_check" in calls[1]
    for c in calls[:2]:
        assert "--model rtdetr_r50vd" in c and "--deterministic" in c and "--data data/dancetrack/train2" in c
    assert "-c " in calls[2] and "rtdetr_r50vd" in calls[2]   # model check of the A and B caches
    assert all(f"runs/dets_rtdetr/train2{x}/{q}.npz" in calls[2] for x in ("", "_check") for q in T2)
    assert "sdb.compare_dets runs/dets_rtdetr/train2 runs/dets_rtdetr/train2_check" in calls[3]
    assert "sdb.run_schedules" in calls[4] and "--det-score 0.5" in calls[4]
    assert "--dets runs/dets_rtdetr/train2" in calls[4] and "--tracker lk" in calls[4]
    man = (tmp_path / "data_manifest/d23_train2_rtdetr.sha256").read_text().splitlines()
    sha = {q: hashlib.sha256(f"runs/dets_rtdetr/train2 {q}\n".encode()).hexdigest() for q in T2}
    assert man == [f"{sha[q]}  runs/dets_rtdetr/train2/{q}.npz" for q in T2]
    assert not (tmp_path / "data_manifest/d23_train2_rtdetr.sha256.tmp").exists()
    # a resumed pass with the same caches accepts the equal manifest; a different one is refused
    rc2, out2, _ = _run(tmp_path, RUN, {"PIN": "0.5", "D23_RESUME": "1"}, T2)
    assert rc2 == 1 and "differs" not in out2
    (tmp_path / "data_manifest/d23_train2_rtdetr.sha256").write_text("\n".join(man[1:]) + "\n")
    os.remove(tmp_path / "fake.log")
    rc3, out3, log3 = _run(tmp_path, RUN, {"PIN": "0.5", "D23_RESUME": "1"}, T2)
    assert rc3 == 7 and "differs" in out3 and "RUN_SCHEDULES" not in log3


# ---- final-review fixes: committed gate guard, scripts/ clean, resume refusal, model check ----

def _dirty_scripts(t, how, script):
    if how == "modified":   # a trailing comment in the committed script itself
        with open(t / "scripts" / script.name, "a") as fh:
            fh.write("# edited\n")
    else:
        (t / "scripts/new_helper.sh").write_text("echo x\n")


def test_dev_dry_refuses_on_dirty_scripts(tmp_path):
    for how in ("modified", "untracked"):
        t = tmp_path / how
        t.mkdir()
        _fixture(t, DEV, "## 2026-12-08 · Direction-opened · D23: x\n", T1, "train1")
        _dirty_scripts(t, how, DEV)
        rc, out, log = _run(t, DEV, {}, T1)
        assert rc == 5 and "dirty" in out and log == "" and _made(t) == [], (how, out)


def test_run_dry_refuses_on_dirty_scripts(tmp_path):
    for how in ("modified", "untracked"):
        t = tmp_path / how
        t.mkdir()
        _t2_fixture(t)
        _dirty_scripts(t, how, RUN)
        rc, out, log = _run(t, RUN, {"PIN": "0.5"}, T2)
        assert rc == 5 and "dirty" in out and _nothing_made(t, log), (how, out)


def test_run_dry_refuses_uncommitted_gate_heading(tmp_path):
    ledger = "".join(l + "\n" for l in HEADS.splitlines() if "G-0052" not in l)
    _t2_fixture(tmp_path, ledger=ledger)
    (tmp_path / "research/LEDGER.md").write_text(HEADS)   # heading in the working tree only
    rc, out, log = _run(tmp_path, RUN, {"PIN": "0.5"}, T2)
    assert rc == 5 and "Gate-committed · G-0052" in out and _nothing_made(tmp_path, log)
    _git(tmp_path, "add", "research/LEDGER.md")   # staged is not committed either
    rc, out, log = _run(tmp_path, RUN, {"PIN": "0.5"}, T2)
    assert rc == 5 and "Gate-committed · G-0052" in out and _nothing_made(tmp_path, log)


def test_run_dry_refuses_untracked_gate_file(tmp_path):
    _t2_fixture(tmp_path)
    _git(tmp_path, "rm", "-q", "--cached", "research/gates/G-0051.toml")
    _git(tmp_path, "commit", "-q", "-m", "untrack")
    assert (tmp_path / "research/gates/G-0051.toml").exists()
    rc, out, log = _run(tmp_path, RUN, {"PIN": "0.5"}, T2)
    assert rc == 5 and "refusing" in out and _nothing_made(tmp_path, log)
    _git(tmp_path, "add", "research/gates/G-0051.toml")   # staged, not committed
    rc, out, log = _run(tmp_path, RUN, {"PIN": "0.5"}, T2)
    assert rc == 5 and "refusing" in out and _nothing_made(tmp_path, log)


def test_run_dry_refuses_modified_gate_file(tmp_path):
    # committed at 0.6, working tree says 0.5 (= PIN): HEAD decides, and the file differs from HEAD
    _t2_fixture(tmp_path, gates={"G-0050": "0.5", "G-0051": "0.6", "G-0052": "0.5"})
    (tmp_path / "research/gates/G-0051.toml").write_text(GATE.format(g="G-0051", t="0.5"))
    rc, out, log = _run(tmp_path, RUN, {"PIN": "0.5"}, T2)
    assert rc == 5 and "refusing" in out and _nothing_made(tmp_path, log)
    # committed at 0.5, a working-tree edit elsewhere in the file still refuses
    t = tmp_path / "b"
    t.mkdir()
    _t2_fixture(t)
    with open(t / "research/gates/G-0050.toml", "a") as fh:
        fh.write("# note\n")
    rc, out, log = _run(t, RUN, {"PIN": "0.5"}, T2)
    assert rc == 5 and "refusing" in out and _nothing_made(t, log)
    # committed at 0.6 and unchanged: the HEAD version is grepped
    t = tmp_path / "c"
    t.mkdir()
    _t2_fixture(t, gates={"G-0050": "0.5", "G-0051": "0.6", "G-0052": "0.5"})
    rc, out, log = _run(t, RUN, {"PIN": "0.5"}, T2)
    assert rc == 5 and "--det-score 0.5" in out and _nothing_made(t, log)


def test_run_refuses_existing_manifest_without_resume(tmp_path):
    _t2_fixture(tmp_path)
    man = tmp_path / "data_manifest/d23_train2_rtdetr.sha256"
    man.write_text("anything\n")
    rc, out, log = _run(tmp_path, RUN, {"PIN": "0.5"}, T2)
    assert rc == 7 and "D23_RESUME=1" in out and "manifest" in out and log == ""
    assert not (tmp_path / "runs/dets_rtdetr").exists() and man.read_text() == "anything\n"
    for v in ("", "0", "yes"):
        rc, out, log = _run(tmp_path, RUN, {"PIN": "0.5", "D23_RESUME": v}, T2)
        assert rc == 7 and log == "" and not (tmp_path / "runs/dets_rtdetr").exists(), v


def test_run_model_check_failure_stops_before_compare(tmp_path):
    _t2_fixture(tmp_path)
    rc, out, log = _run(tmp_path, RUN, {"PIN": "0.5", "FAKEMODELBAD": "1"}, T2)
    assert rc == 8 and "rtdetr_r50vd" in out
    assert "MODEL_CHECK" in log and "sdb.compare_dets" not in log and "RUN_SCHEDULES" not in log
    assert not (tmp_path / "data_manifest/d23_train2_rtdetr.sha256").exists()


def test_dev_model_check_failure_stops_before_compare(tmp_path):
    _fixture(tmp_path, DEV, "## 2026-12-08 · Direction-opened · D23: x\n", T1, "train1")
    rc, out, log = _run(tmp_path, DEV, {"FAKEMODELBAD": "1"}, T1)
    assert rc == 8 and "rtdetr_r50vd" in out
    assert "MODEL_CHECK" in log and "sdb.compare_dets" not in log and "RUN_SCHEDULES" not in log


def test_model_check_function_with_real_npz(tmp_path):
    """model_check (same in both scripts) with the real interpreter on small npz files."""
    import numpy as np
    py = str(ROOT / ".venv/bin/python")
    seqs = ["s1", "s2"]
    fns = {_fn("model_check", DEV), _fn("model_check", RUN)}
    assert len(fns) == 1
    fn = fns.pop()

    def put(d, q, **extra):
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
        np.savez(tmp_path / d / f"{q}.npz", boxes=np.zeros((0, 4), np.float32), **extra)

    def check():
        return subprocess.run(["bash", "-c", f'set -euo pipefail; SEQS="s1 s2"; PY="{py}"\n{fn}'
                               f'model_check A B; echo OK'], cwd=tmp_path, capture_output=True, text=True,
                              env={"PATH": "/usr/bin:/bin"})
    for d in ("A", "B"):
        for q in seqs:
            put(d, q, model=np.array("rtdetr_r50vd"))
    p = check()
    assert p.returncode == 0 and "OK" in p.stdout, p.stderr
    for bad in ({"model": np.array("resnet50_fpn_v2")}, {}):   # another model, or no key (default model)
        put("B", "s2", **bad)
        p = check()
        assert p.returncode == 8 and "OK" not in p.stdout and "B/s2.npz" in p.stderr, (bad, p.stderr)
    put("B", "s2", model=np.array("rtdetr_r50vd"))
    (tmp_path / "A/s1.npz").unlink()   # a missing file
    p = check()
    assert p.returncode == 8 and "OK" not in p.stdout
