"""Static and fixture checks of scripts/d24_pp22.sh (D24 gate run on 40 PersonPath22 videos). The script is
never run on real data here: guards and passes run in temporary fixture repositories with a fake
.venv/bin/python (sdb.detect writes stand-in caches; sdb.run_schedules fails, or with FAKERUN=1 writes a
stand-in CSV, run dir and meta through the real interpreter)."""
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "scripts/d24_pp22.sh"
REALPY = ROOT / ".venv/bin/python"
UIDS = [f"uid_vid_{n:05d}" for n in range(100, 140)]
SMOKE = ["uid_vid_00021", "uid_vid_00022"]
HEADS = "".join(f"## 2026-12-09 · Gate-committed · {g}: x\n" for g in ("G-0053", "G-0054", "G-0055"))
GATE = 'id = "{g}"\nmetric = "python -m sdb.gate_stats {g} ... --det-score {t} (pinned)."\n'


def _src():
    return RUN.read_text()


def _code():
    return "\n".join(l for l in _src().splitlines() if not l.lstrip().startswith("#"))


def _fn(name):
    m = re.search(rf"^{name}\(\) \{{.*?^\}}\n", _src(), re.S | re.M)
    assert m, name
    return m.group(0)


def test_script_exists_and_is_executable():
    assert RUN.is_file() and RUN.stat().st_mode & 0o111
    assert _src().startswith("#!/usr/bin/env bash\n") and "set -euo pipefail" in _src()


def test_guards_before_any_data_access():
    s, code = _src(), _code()
    assert "for g in G-0053 G-0054 G-0055; do" in s and "git show HEAD:research/LEDGER.md" in code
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
    for tok in ("data/personpath22", "mkdir", "sha256sum", "sdb.", "rm ", "runs/"):
        assert code.index(tok) > ci, tok
    assert "dancetrack" not in code and "train2" not in code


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
    assert "MAN=$MDIR/d24_pp22_rtdetr.sha256; LMAN=$MDIR/d24_pp22_light.sha256" in s
    assert "DETS=runs/dets_rtdetr/pp22; LDETS=runs/dets_light/pp22" in s and "MDIR=data_manifest" in s
    assert "exit 3" in _fn("compare") and "exit 8" in _fn("model_check")
    code = _code()
    resume = code.index('if [ -f "$m" ] && [ "${D24_RESUME:-}" != 1 ]; then')
    assert code.index("git status --porcelain -- sdb configs scripts") < resume < code.index('[ -f "$VIDEOS" ]')
    assert re.search(r"exit 7", code[resume:resume + 300])


def test_arms_and_arguments():
    s = _src()
    arms = [m.group(1) for m in re.finditer(r"^run_arm \$R/(\w+) ", s, re.M)]
    assert arms == ["lk_A", "lk_B", "d10_A", "d10_B"]
    assert re.findall(r"^run_arm \$R/lk_\w (\S+) \$\(\(N \* 41\)\) --tracker lk "
                      r"--schedules every stride4 stride8 stride12 stride16$", s, re.M) == ["$LK", "$C/d24_pp22_lk_B.csv"]
    assert re.findall(r"^run_arm \$R/d10_\w (\S+) \$\(\(N \* 12\)\) \$D10ARGS$", s, re.M) == \
        ["$D10", "$C/d24_pp22_d10_B.csv"]
    assert ('D10ARGS="--tracker light --light-dets $LDETS --carrier-config configs/d10_attempt01.json '
            '--schedules stride12"') in s
    assert "LK=$RES/d24_pp22_lk.csv; D10=$RES/d24_pp22_d10.csv" in s and "RES=results" in s
    assert "R=runs/d24_pp22;" in s and '[ "$N" -eq 40 ]' in s
    fn = _fn("run_arm")
    for tok in ("$TS $PY -m sdb.run_schedules", "--workers 4", '--dets "$DETS"', '--det-score "$PIN"',
                '--eval-frames "$KF"', '--eval-gt "$KFGT"', '--data "$DATA"', "--seqs $SEQS", "$(resume_flag"):
        assert tok in fn, tok
    assert "DATA=data/personpath22; KFGT=data/personpath22_kf" in s and "KF=$DATA/keyframes.json" in s
    assert 'TS="taskset -c 0-6,8-11"' in s and "$TS $PY -m sdb.detect" in _fn("build_cache")
    ab = [m.start() for m in re.finditer(r"^scripts/ab_check\.sh", s, re.M)]
    assert len(ab) == 2 and s.index("run_arm $R/lk_B") < ab[0] < s.index("run_arm $R/d10_A")
    assert s.index("run_arm $R/d10_B") < ab[1]
    assert "sdb.gate_stats" not in _code() and "HOTA" not in _code()
    for k in ("det_score", "dets_sha256", "light_dets_sha256", "eval_frames_sha256", "carrier_config_sha256",
              "exit 6"):
        assert k in s, k


def test_env_only_pin_resume_smoke():
    s = _src()
    assert set(re.findall(r"\$\{?(D24_[A-Z_]+)", s)) == {"D24_RESUME", "D24_SMOKE"}
    assert "${PIN:-}" in s
    assert not re.search(r"--force|SKIP|OVERRIDE|--limit|LIMIT|SEQS=\$\{", _code())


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
exit 0
"""

FAKE_RS = r"""
import hashlib, json, sys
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
     "eval_frames_sha256": sha(opt["eval-frames"][0])}
if "light-dets" in opt:
    m["carrier_config_sha256"] = sha(opt["carrier-config"][0])
    m["light_dets_sha256"] = {q: sha(f"{opt['light-dets'][0]}/{q}.npz") for q in seqs}
import os, subprocess
m["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
bad = os.environ.get("FAKEMETABAD")
if bad == "git_commit_all":   # both arms at one commit, but not the HEAD the script started at
    m["git_commit"] = "1" * 40
elif bad and m["tracker"] == "light":
    m[bad] = "0" * 64
Path(str(out) + ".meta.json").write_text(json.dumps(m))
"""


def _git(t, *a):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=t, check=True,
                          capture_output=True, text=True).stdout


def _fixture(t, ledger=HEADS, gates=None, uids=UIDS, smoke=False, sample=True, gtman=True):
    gates = {g: "0.6" for g in ("G-0053", "G-0054", "G-0055")} if gates is None else gates
    (t / "scripts").mkdir(parents=True)
    shutil.copy(RUN, t / "scripts/d24_pp22.sh")
    shutil.copy(ROOT / "scripts/ab_check.sh", t / "scripts/ab_check.sh")
    (t / "research/gates").mkdir(parents=True)
    (t / "research/LEDGER.md").write_text(ledger)
    for g, v in gates.items():
        (t / f"research/gates/{g}.toml").write_text(GATE.format(g=g, t=v))
    (t / "configs").mkdir()
    (t / "configs/d10_attempt01.json").write_text('{"carrier": "light"}\n')
    (t / "data_manifest").mkdir()
    if sample:
        (t / "data_manifest/d24_pp22_videos.txt").write_text("".join(q + "\n" for q in reversed(uids)))
    data, kfgt = ("runs/scratch/pp22_smoke", "runs/scratch/pp22_smoke_kf") if smoke else \
        ("data/personpath22", "data/personpath22_kf")
    used = SMOKE if smoke else uids
    for q in used:
        (t / data / q / "img1").mkdir(parents=True, exist_ok=True)
        (t / data / q / "img1/00000001.jpg").write_bytes(b"j")
        (t / kfgt / q / "gt").mkdir(parents=True, exist_ok=True)
        (t / kfgt / q / "gt/gt.txt").write_text("1,1,1,1,2,2,1,1,1\n")
        (t / data / q / "gt").mkdir(parents=True, exist_ok=True)
        (t / data / q / "gt/gt.txt").write_text(f"1,1,1,1,2,2,1,1,1\n3,{q[-2:]},1,1,2,2,1,1,1\n")
    (t / data / "keyframes.json").write_text(json.dumps({q: [1] for q in sorted(used)}))
    if gtman and not smoke:   # data_manifest/d24_pp22_gt.sha256 as committed in Task 3
        files = ([f"{data}/{q}/gt/gt.txt" for q in uids] + [f"{data}/keyframes.json"]
                 + [f"{kfgt}/{q}/gt/gt.txt" for q in uids])
        (t / "data_manifest/d24_pp22_gt.sha256").write_text("".join(
            f"{hashlib.sha256((t / f).read_bytes()).hexdigest()}  {f}\n" for f in dict.fromkeys(files)))
    if smoke:
        (t / "runs/scratch/pp22_smoke_videos.txt").write_text("".join(q + "\n" for q in SMOKE))
    (t / ".gitignore").write_text("data/\nruns/\nresults/\nfake.log\n")
    fake = t / ".venv/bin"
    fake.mkdir(parents=True)
    (fake / "python").write_text(FAKE_PY)
    (fake / "python").chmod(0o755)
    (t / "fake_rs.py").write_text(FAKE_RS)
    _git(t, "init", "-q")
    _git(t, "add", "-A")
    _git(t, "commit", "-q", "--allow-empty", "-m", "fixture")


def _run(t, env, seqs=UIDS):
    log = t / "fake.log"
    p = subprocess.run(["bash", "scripts/d24_pp22.sh"], cwd=t, capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin", "FAKELOG": str(log), "FAKESEQS": " ".join(seqs),
                            "REALPY": str(REALPY), "FAKERS": str(t / "fake_rs.py"), "HOME": str(t), **env})
    return p.returncode, p.stdout + p.stderr, (log.read_text() if log.exists() else "")


def _made(t):
    out = []
    for p in t.rglob("*"):
        r = p.relative_to(t)
        if ".git" in r.parts or r.parts[0] in ("data", "scripts", "research", "configs", ".venv"):
            continue
        if str(r).startswith("runs/scratch/pp22_smoke") or r.name in ("fake.log", "fake_rs.py", ".gitignore",
                                                                       "d24_pp22_videos.txt",
                                                                       "d24_pp22_gt.sha256"):
            continue
        if p.is_file():
            out.append(str(r))
    return sorted(out)


def test_dry_refuses_without_each_gate_heading(tmp_path):
    for i, g in enumerate(("G-0053", "G-0054", "G-0055")):
        t = tmp_path / str(i)
        _fixture(t, ledger="".join(l + "\n" for l in HEADS.splitlines() if g not in l))
        rc, out, log = _run(t, {"PIN": "0.6"})
        assert rc == 5 and f"Gate-committed · {g}" in out and log == "" and _made(t) == []


def test_dry_refuses_uncommitted_heading(tmp_path):
    _fixture(tmp_path, ledger="".join(l + "\n" for l in HEADS.splitlines() if "G-0055" not in l))
    (tmp_path / "research/LEDGER.md").write_text(HEADS)
    rc, out, log = _run(tmp_path, {"PIN": "0.6"})
    assert rc == 5 and "G-0055" in out and log == ""
    _git(tmp_path, "add", "research/LEDGER.md")
    rc, out, log = _run(tmp_path, {"PIN": "0.6"})
    assert rc == 5 and log == ""


def test_dry_refuses_on_pin_problems(tmp_path):
    cases = [({}, None), ({"PIN": ""}, None), ({"PIN": "0.5"}, None), ({"PIN": "0.60"}, None),
             ({"PIN": "0.6"}, {"G-0053": "0.6", "G-0054": "0.6", "G-0055": "0.5"}),
             ({"PIN": "0.6"}, {"G-0053": "0.6", "G-0054": "0.6"}),
             ({"PIN": "0.6"}, {"G-0053": "0.65", "G-0054": "0.6", "G-0055": "0.6"})]
    for i, (env, gates) in enumerate(cases):
        t = tmp_path / str(i)
        _fixture(t, gates=gates)
        rc, out, log = _run(t, env)
        assert rc == 5 and "refusing" in out and log == "" and _made(t) == [], (env, gates, out)
    t = tmp_path / "two"
    _fixture(t)
    with open(t / "research/gates/G-0054.toml", "a") as fh:
        fh.write('comparison = "--det-score 0.7"\n')
    _git(t, "commit", "-qam", "two thresholds")
    rc, out, log = _run(t, {"PIN": "0.6"})
    assert rc == 5 and log == ""


def test_dry_refuses_modified_or_untracked_gate_file(tmp_path):
    t = tmp_path / "mod"
    _fixture(t)
    with open(t / "research/gates/G-0053.toml", "a") as fh:
        fh.write("# note\n")
    rc, out, log = _run(t, {"PIN": "0.6"})
    assert rc == 5 and log == ""
    t = tmp_path / "untracked"
    _fixture(t)
    _git(t, "rm", "-q", "--cached", "research/gates/G-0054.toml")
    _git(t, "commit", "-q", "-m", "untrack")
    rc, out, log = _run(t, {"PIN": "0.6"})
    assert rc == 5 and log == ""


def test_dry_refuses_uncommitted_or_changed_videos_list(tmp_path):
    t = tmp_path / "changed"
    _fixture(t)
    (t / "data_manifest/d24_pp22_videos.txt").write_text("".join(q + "\n" for q in UIDS))   # reordered
    rc, out, log = _run(t, {"PIN": "0.6"})
    assert rc == 5 and "d24_pp22_videos.txt" in out and log == ""
    t = tmp_path / "missing"
    _fixture(t, sample=False)
    rc, out, log = _run(t, {"PIN": "0.6"})
    assert rc == 5 and log == ""


def test_dry_refuses_on_dirty_sdb_configs_scripts(tmp_path):
    for i, (path, body) in enumerate((("sdb/x.py", "x = 1\n"), ("configs/d10_attempt01.json", "{}\n"),
                                      ("scripts/new.sh", "echo\n"), ("scripts/d24_pp22.sh", None))):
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
    for i, name in enumerate(("d24_pp22_light.sha256", "d24_pp22_rtdetr.sha256")):
        t = tmp_path / str(i)
        _fixture(t)
        (t / "data_manifest" / name).write_text("anything\n")
        for v in (None, "", "0", "yes"):
            rc, out, log = _run(t, {"PIN": "0.6"} if v is None else {"PIN": "0.6", "D24_RESUME": v})
            assert rc == 7 and "D24_RESUME=1" in out and log == "" and not (t / "runs").exists(), (name, v)
        assert (t / "data_manifest" / name).read_text() == "anything\n"


def test_exit_4_on_bad_uid_list_or_missing_data(tmp_path):
    t = tmp_path / "39"
    _fixture(t, uids=UIDS[:-1])
    rc, out, log = _run(t, {"PIN": "0.6"}, UIDS[:-1])
    assert rc == 4 and "need 40" in out and log == ""
    t = tmp_path / "dup"
    _fixture(t, uids=UIDS[:-1] + [UIDS[0]])
    rc, out, log = _run(t, {"PIN": "0.6"})
    assert rc == 4 and "repeated" in out and log == ""
    t = tmp_path / "noimg"
    _fixture(t)
    shutil.rmtree(t / f"data/personpath22/{UIDS[7]}/img1")
    rc, out, log = _run(t, {"PIN": "0.6"})
    assert rc == 4 and UIDS[7] in out and log == ""
    t = tmp_path / "nokfgt"
    _fixture(t)
    (t / f"data/personpath22_kf/{UIDS[3]}/gt/gt.txt").unlink()
    rc, out, log = _run(t, {"PIN": "0.6"})
    assert rc == 4 and log == ""
    t = tmp_path / "nokf"
    _fixture(t)
    (t / "data/personpath22/keyframes.json").unlink()
    rc, out, log = _run(t, {"PIN": "0.6"})
    assert rc == 4 and "keyframes.json" in out and log == ""


def test_fake_pass_writes_both_manifests_before_first_run(tmp_path):
    _fixture(tmp_path)
    rc, out, log = _run(tmp_path, {"PIN": "0.6"})
    assert rc == 1, out   # the fake run_schedules fails on the first arm
    calls = [l for l in log.splitlines() if l.startswith(("PY", "RUN", "MODEL"))]
    seqs = " ".join(sorted(UIDS))
    assert "sdb.detect --model mobilenet_v3_large_fpn --data data/personpath22" in calls[0]
    assert calls[0].endswith(f"--seqs {seqs} --out runs/dets_light/pp22")
    assert calls[1].endswith("--out runs/dets_light/pp22_check") and "--deterministic" not in calls[0] + calls[1]
    assert calls[2].startswith("PY -X faulthandler -c") and "mobilenet_v3_large_fpn" in calls[2]
    assert all(f"runs/dets_light/pp22{x}/{q}.npz" in calls[2] for x in ("", "_check") for q in UIDS)
    assert calls[3] == "MODEL_CHECK"
    assert "sdb.compare_dets runs/dets_light/pp22 runs/dets_light/pp22_check --seqs" in calls[4]
    assert "sdb.detect --model rtdetr_r50vd --deterministic --data data/personpath22" in calls[5]
    assert calls[5].endswith("--out runs/dets_rtdetr/pp22") and calls[6].endswith("--out runs/dets_rtdetr/pp22_check")
    assert "rtdetr_r50vd" in calls[7] and calls[8] == "MODEL_CHECK"
    assert "sdb.compare_dets runs/dets_rtdetr/pp22 runs/dets_rtdetr/pp22_check" in calls[9]
    rs = calls[10]
    assert "sdb.run_schedules --data data/personpath22" in rs and "--det-score 0.6" in rs
    assert "--eval-frames data/personpath22/keyframes.json --eval-gt data/personpath22_kf" in rs
    assert "--dets runs/dets_rtdetr/pp22" in rs and "--tracker lk" in rs and "--workers 4" in rs
    for name, d in (("d24_pp22_light.sha256", "runs/dets_light/pp22"), ("d24_pp22_rtdetr.sha256", "runs/dets_rtdetr/pp22")):
        man = (tmp_path / "data_manifest" / name).read_text().splitlines()
        want = [hashlib.sha256((d + " " + q + "\n").encode()).hexdigest() + f"  {d}/{q}.npz" for q in sorted(UIDS)]
        assert man == want
        assert not (tmp_path / "data_manifest" / (name + ".tmp")).exists()
    assert "uid_vid" in out and "HOTA" not in out
    # resume with the same caches accepts equal manifests; a differing one is refused before any run
    rc2, out2, _ = _run(tmp_path, {"PIN": "0.6", "D24_RESUME": "1"})
    assert rc2 == 1 and "differs" not in out2
    m = tmp_path / "data_manifest/d24_pp22_rtdetr.sha256"
    m.write_text("\n".join(m.read_text().splitlines()[1:]) + "\n")
    os.remove(tmp_path / "fake.log")
    rc3, out3, log3 = _run(tmp_path, {"PIN": "0.6", "D24_RESUME": "1"})
    assert rc3 == 7 and "differs" in out3 and "RUN_SCHEDULES" not in log3


def test_model_check_or_compare_failure_stops_before_manifest(tmp_path):
    for i, env in enumerate(({"FAKEMODELBAD": "1"}, {"FAKECMPBAD": "1"})):
        t = tmp_path / str(i)
        _fixture(t)
        rc, out, log = _run(t, {"PIN": "0.6", **env})
        assert rc == (8 if "FAKEMODELBAD" in env else 3), out
        assert "RUN_SCHEDULES" not in log and "rtdetr" not in log
        assert not (t / "data_manifest/d24_pp22_light.sha256").exists()


def test_full_fake_pass_ab_and_meta_check(tmp_path):
    _fixture(tmp_path)
    rc, out, log = _run(tmp_path, {"PIN": "0.6", "FAKERUN": "1"})
    assert rc == 0, out
    assert "A == B" in out and "d24 pp22: A == B (both arms, PIN 0.6, 40 uids)" in out
    assert log.count("RUN_SCHEDULES") == 4
    assert len((tmp_path / "results/d24_pp22_lk.csv").read_text().splitlines()) == 1641
    assert len((tmp_path / "results/d24_pp22_d10.csv").read_text().splitlines()) == 481
    assert (tmp_path / "runs/d24_pp22/check/d24_pp22_lk_B.csv").exists()
    for bad in ("eval_frames_sha256", "light_dets_sha256", "carrier_config_sha256", "git_commit",
                "git_commit_all"):
        t = tmp_path / bad
        _fixture(t)
        rc, out, log = _run(t, {"PIN": "0.6", "FAKERUN": "1", "FAKEMETABAD": bad})
        assert rc == 6 and "meta mismatch" in out, bad


def test_smoke_mode_paths_and_sample_overlap_refused(tmp_path):
    t = tmp_path / "ok"
    _fixture(t, smoke=True)
    rc, out, log = _run(t, {"PIN": "0.6", "D24_SMOKE": "1", "FAKERUN": "1"}, SMOKE)
    assert rc == 0, out
    assert "--data runs/scratch/pp22_smoke " in log and "--out runs/scratch/d24_smoke/dets_light/pp22" in log
    assert "--eval-frames runs/scratch/pp22_smoke/keyframes.json --eval-gt runs/scratch/pp22_smoke_kf" in log
    assert (t / "runs/scratch/d24_smoke/d24_pp22_rtdetr.sha256").exists()
    assert len((t / "runs/scratch/d24_smoke/results/d24_pp22_lk.csv").read_text().splitlines()) == 2 * 41 + 1
    assert not (t / "data_manifest/d24_pp22_rtdetr.sha256").exists() and not (t / "results").exists()
    assert "data/personpath22" not in log
    t = tmp_path / "overlap"
    _fixture(t, smoke=True, uids=UIDS[:-1] + [SMOKE[1]])
    rc, out, log = _run(t, {"PIN": "0.6", "D24_SMOKE": "1"}, SMOKE)
    assert rc == 5 and SMOKE[1] in out and log == ""


# ---- fix round 1: GT / key-frame manifest check before any cache ----

def test_gt_manifest_check_is_before_any_cache_and_not_in_smoke():
    s, code = _src(), _code()
    i = code.index('sha256sum -c --quiet "$GTMAN"')
    assert code.index('[ -f "$KF" ] ||') < i < code.index('build_cache "$LDETS"')
    assert re.search(r"exit 4", code[i:i + 200]) and "GTMAN=data_manifest/d24_pp22_gt.sha256" in s
    assert 'HEAD0=$(git rev-parse HEAD)' in s


def test_modified_gt_or_keyframes_exit_4_before_any_python(tmp_path):
    cases = {"keyframes": "data/personpath22/keyframes.json", "kfgt": f"data/personpath22_kf/{UIDS[5]}/gt/gt.txt",
             "gt": f"data/personpath22/{UIDS[9]}/gt/gt.txt"}
    for name, f in cases.items():
        t = tmp_path / name
        _fixture(t)
        with open(t / f, "a") as fh:
            fh.write("\n")
        rc, out, log = _run(t, {"PIN": "0.6"})
        assert rc == 4 and "d24_pp22_gt.sha256" in out and log == "" and _made(t) == [], (name, out)
    t = tmp_path / "noman"
    _fixture(t, gtman=False)
    rc, out, log = _run(t, {"PIN": "0.6"})
    assert rc == 4 and log == "" and _made(t) == []
    t = tmp_path / "nokfline"   # a manifest without the keyframes.json line
    _fixture(t)
    m = t / "data_manifest/d24_pp22_gt.sha256"
    m.write_text("".join(l + "\n" for l in m.read_text().splitlines() if "keyframes.json" not in l))
    rc, out, log = _run(t, {"PIN": "0.6"})   # uncommitted manifest edit: refused before the content check
    assert rc == 5 and "d24_pp22_gt.sha256" in out and log == "" and _made(t) == []
    _git(t, "add", "data_manifest/d24_pp22_gt.sha256")
    _git(t, "commit", "-q", "-m", "manifest without keyframes line")
    rc, out, log = _run(t, {"PIN": "0.6"})   # committed but without the keyframes.json line
    assert rc == 4 and "keyframes.json" in out and log == ""
