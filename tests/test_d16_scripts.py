"""D16 scripts: the pin guard of scripts/d16_mot17.sh (scripts/d16_pin_guard.sh) on a fixture repository,
the MOT17 cache check against data_manifest/README.md, scripts/mot17_prepare.sh on fixture zips (the
three-copy check), the smoke-only overrides of scripts/d16_caches.sh, and static checks of the scripts.

The guard is a shell function taking the ledger, config and attempt CSV paths as arguments; d16_mot17.sh
calls it with research/LEDGER.md, configs/d16_attemptNN.json and results/d16_dev_attemptNN.csv
written out and has no environment variable that redirects them."""
import hashlib
import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUARD = ROOT / "scripts/d16_pin_guard.sh"
MOT = ROOT / "scripts/d16_mot17.sh"
ATTEMPT = ROOT / "scripts/d16_attempt.sh"
CACHES = ROOT / "scripts/d16_caches.sh"
PREP = ROOT / "scripts/mot17_prepare.sh"
SEQS = ["MOT17-02", "MOT17-04", "MOT17-05", "MOT17-09", "MOT17-10", "MOT17-11", "MOT17-13"]


def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True,
                          env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
                               "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
                               "PATH": "/usr/bin:/bin", "HOME": str(cwd)}).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    (r / "sdb").mkdir(parents=True)
    (r / "sdb/track.py").write_text("x = 1\n")
    (r / "sdb/gate_stats.py").write_text("g = 1\n")
    (r / "configs").mkdir()
    (r / "configs/c.json").write_text('{"carrier": "sot", "model": "vit", "min_score": 0.0}\n')
    (r / "results").mkdir()
    _git(r, "init", "-q")
    _git(r, "add", "-A")
    _git(r, "commit", "-qm", "one")
    _meta(r, _git(r, "rev-parse", "HEAD"), _sha(r))
    return r


def _sha(repo):
    return hashlib.sha256((repo / "configs/c.json").read_bytes()).hexdigest()


def _meta(repo, commit, csha):
    (repo / "results/a.csv").write_text("schedule\n")
    (repo / "results/a.csv.meta.json").write_text(json.dumps(
        {"tracker": "sot", "git_commit": commit, "carrier_config_sha256": csha}))


def _guard(repo, ledger, cfg="configs/c.json", att="results/a.csv"):
    p = subprocess.run(["bash", "-c", f'set -euo pipefail; source "{GUARD}"; pin_guard16 "$1" "$2" "$3"',
                        "x", str(ledger), cfg, att], cwd=repo, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def _ledger(repo, body):
    p = repo / "LEDGER.md"
    p.write_text(body)
    return p


HEAD = ("## 2026-11-26 10:00 · Ruling · D16: configs/d16_attempt01.json pinned for G-0035, G-0036 "
        "and G-0037\n")


def _c(repo):
    return json.loads((repo / "results/a.csv.meta.json").read_text())["git_commit"]


# ---- pin guard ----
def test_guard_passes_with_heading_sha_and_meta_commit(repo):
    c = _c(repo)
    led = _ledger(repo, f"## other\nx\n{HEAD}config sha256 {_sha(repo)}, commit {c}\n## next\ny\n")
    rc, out = _guard(repo, led)
    assert rc == 0, out
    assert _sha(repo) in out and c in out


def test_guard_refuses_without_pin_heading(repo):
    c = _c(repo)
    led = _ledger(repo, f"## 2026-11-26 · Ruling · something else\n{_sha(repo)} {c}\n"
                        f"## 2026-11-26 · Decision · pinned for G-0035\n"
                        f"## 2026-11-26 · Ruling · pinned for G-0032\n")
    rc, out = _guard(repo, led)
    assert rc == 5 and "no pin Ruling" in out


def test_guard_refuses_two_pin_rulings(repo):
    c = _c(repo)
    other = _git(repo, "rev-parse", "HEAD^{tree}")
    led = _ledger(repo, f"{HEAD}{_sha(repo)} {other}\n## x\ny\n{HEAD}commit {c}\n")
    rc, out = _guard(repo, led)
    assert rc == 5 and "exactly one" in out
    assert _guard(repo, _ledger(repo, f"{HEAD}{_sha(repo)} {c}\n{HEAD}{_sha(repo)} {c}\n"))[0] == 5


def test_guard_refuses_when_config_sha_not_quoted_in_the_pin_entry(repo):
    c = _c(repo)
    rc, out = _guard(repo, _ledger(repo, f"## a\n{_sha(repo)}\n{HEAD}commit {c}\n"))
    assert rc == 5 and "not quoted" in out


def test_guard_refuses_when_the_meta_commit_is_not_quoted(repo):
    rc, out = _guard(repo, _ledger(repo, f"{HEAD}{_sha(repo)}\n"))
    assert rc == 5 and "does not quote" in out
    other = _git(repo, "rev-parse", "HEAD^{tree}")
    rc, out = _guard(repo, _ledger(repo, f"{HEAD}{_sha(repo)} {other}\n"))
    assert rc == 5 and "does not quote" in out
    assert _guard(repo, _ledger(repo, f"{HEAD}{_sha(repo)} {_c(repo)}0\n"))[0] == 5


def test_guard_refuses_when_meta_config_sha_differs(repo):
    c = _c(repo)
    _meta(repo, c, "0" * 64)
    rc, out = _guard(repo, _ledger(repo, f"{HEAD}{_sha(repo)} {c}\n"))
    assert rc == 5 and "carrier_config_sha256" in out


def test_guard_refuses_when_sdb_track_py_changed_after_the_commit(repo):
    c = _c(repo)
    (repo / "sdb/track.py").write_text("x = 2\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "track changed")
    rc, out = _guard(repo, _ledger(repo, f"{HEAD}{_sha(repo)} {c}\n"))
    assert rc == 5 and "sdb/ differs" in out


def test_guard_accepts_a_change_only_in_sdb_gate_stats(repo):
    c = _c(repo)
    (repo / "sdb/gate_stats.py").write_text("g = 2\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "gate_stats only")
    rc, out = _guard(repo, _ledger(repo, f"{HEAD}{_sha(repo)} {c}\n"))
    assert rc == 0, out


def test_guard_refuses_gate_stats_plus_other_sdb_change(repo):
    c = _c(repo)
    (repo / "sdb/gate_stats.py").write_text("g = 2\n")
    (repo / "sdb/new.py").write_text("n = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "both")
    assert _guard(repo, _ledger(repo, f"{HEAD}{_sha(repo)} {c}\n"))[0] == 5


def test_guard_returns_2_on_missing_config_or_meta(repo):
    led = _ledger(repo, f"{HEAD}{_sha(repo)} {_c(repo)}\n")
    rc, out = _guard(repo, led, cfg="configs/none.json")
    assert rc == 2 and "missing" in out
    rc, out = _guard(repo, led, att="results/none.csv")
    assert rc == 2 and "missing" in out


# ---- MOT17 cache check against data_manifest/README.md ----
def _fn(script, name):
    m = re.search(rf"^{name}\(\) \{{.*?^\}}\n", script.read_text(), re.S | re.M)
    assert m, (script, name)
    return m.group(0)


def _manifest_run(cwd, man):
    fn = _fn(MOT, "manifest_check")
    p = subprocess.run(["bash", "-c", f'set -euo pipefail; SEQS="{" ".join(SEQS)}"\n{fn}'
                       'manifest_check "$1" runs/dets/mot17_train runs/dets_light/mot17_train',
                       "x", str(man)], cwd=cwd, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def test_manifest_check_on_fixtures(tmp_path):
    lines = []
    for d in ("runs/dets/mot17_train", "runs/dets_light/mot17_train"):
        (tmp_path / d).mkdir(parents=True)
        for q in SEQS:
            f = tmp_path / d / f"{q}.npz"
            f.write_bytes(f"{d}{q}".encode())
            lines.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {d}/{q}.npz")
    man = tmp_path / "README.md"
    man.write_text("# manifest\n\n```\n" + "\n".join(lines) + "\n```\n")
    assert _manifest_run(tmp_path, man) == (0, "")
    man.write_text("\n".join(lines[:-1]) + "\n")                       # one line missing
    rc, out = _manifest_run(tmp_path, man)
    assert rc == 7 and "runs/dets_light/mot17_train/MOT17-13.npz" in out
    man.write_text("\n".join(lines + [lines[0]]) + "\n")               # duplicated line
    assert _manifest_run(tmp_path, man)[0] == 7
    man.write_text("\n".join(lines) + "\n")
    (tmp_path / "runs/dets/mot17_train/MOT17-05.npz").write_bytes(b"changed")
    rc, out = _manifest_run(tmp_path, man)
    assert rc == 7 and "MOT17-05.npz sha256" in out
    (tmp_path / "runs/dets/mot17_train/MOT17-05.npz").unlink()
    rc, out = _manifest_run(tmp_path, man)
    assert rc == 7 and "missing" in out


# ---- mot17_prepare.sh on fixture zips ----
def _zip(path, differ=None, seqs=SEQS):
    """MOT17.zip fixture: 2 frames per copy; differ = (seq, copy, 'img' | 'gt') changes one file."""
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("MOT17/", "")
        z.writestr("MOT17/test/MOT17-01-FRCNN/img1/000001.jpg", b"test")
        for q in seqs:
            for v in ("DPM", "FRCNN", "SDP"):
                b = f"MOT17/train/{q}-{v}/"
                for i in (1, 2):
                    data = f"{q} frame {i}".encode()
                    if differ == (q, v, "img") and i == 2:
                        data += b"x"
                    z.writestr(f"{b}img1/{i:06d}.jpg", data)
                gt = f"1,1,10,10,20,40,1,1,1.0\n{q}\n"
                z.writestr(f"{b}gt/gt.txt", gt + ("x" if differ == (q, v, "gt") else ""))
                z.writestr(f"{b}det/det.txt", f"{v} det\n")
                z.writestr(f"{b}seqinfo.ini", f"[Sequence]\r\nname={q}-{v}\r\nimDir=img1\r\nframeRate=30\r\n"
                                              f"seqLength=2\r\nimWidth=64\r\nimHeight=48\r\nimExt=.jpg\r\n")


def _prep(tmp_path, **kw):
    t = tmp_path / "proj"
    (t / "scripts").mkdir(parents=True)
    shutil.copy(PREP, t / "scripts/mot17_prepare.sh")
    (t / "data/raw/mot17").mkdir(parents=True)
    _zip(t / "data/raw/mot17/MOT17.zip", **kw)
    return t


def _run_prep(t):
    p = subprocess.run(["bash", str(t / "scripts/mot17_prepare.sh")], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def test_prepare_lays_out_the_frcnn_copy(tmp_path):
    t = _prep(tmp_path)
    rc, out = _run_prep(t)
    assert rc == 0, out
    tr = t / "data/mot17/train"
    assert sorted(p.name for p in tr.iterdir()) == SEQS
    for q in SEQS:
        assert sorted(p.relative_to(tr / q).as_posix() for p in (tr / q).rglob("*") if p.is_file()) == [
            "gt/gt.txt", "img1/000001.jpg", "img1/000002.jpg", "seqinfo.ini"]
        ini = (tr / q / "seqinfo.ini").read_text()
        assert f"name={q}\n" in ini.replace("\r", "") and "FRCNN" not in ini
        assert (tr / q / "img1/000002.jpg").read_bytes() == f"{q} frame 2".encode()
        assert hashlib.sha256((tr / q / "gt/gt.txt").read_bytes()).hexdigest() in out
    assert [p.name for p in (t / "data/mot17").iterdir()] == ["train"]   # no temp dir left
    rc, out = _run_prep(t)                                                 # refuses to overwrite
    assert rc == 5 and "exists" in out


@pytest.mark.parametrize("differ", [("MOT17-09", "SDP", "img"), ("MOT17-02", "DPM", "img"),
                                    ("MOT17-13", "FRCNN", "img"), ("MOT17-04", "SDP", "gt")])
def test_prepare_fails_and_writes_nothing_when_one_copy_differs(tmp_path, differ):
    t = _prep(tmp_path, differ=differ)
    rc, out = _run_prep(t)
    assert rc != 0 and f"{differ[0]}:" in out
    assert not (t / "data/mot17/train").exists()
    assert list((t / "data/mot17").iterdir()) == []


def test_prepare_fails_on_a_different_train_set(tmp_path):
    t = _prep(tmp_path, seqs=SEQS[:-1])
    rc, out = _run_prep(t)
    assert rc == 4 and not (t / "data/mot17/train").exists()


# ---- d16_caches.sh: overrides for smoke runs only ----
def _caches(tmp_path, env, args=()):
    t = tmp_path / "proj"
    (t / "scripts").mkdir(parents=True, exist_ok=True)
    shutil.copy(CACHES, t / "scripts/d16_caches.sh")
    p = subprocess.run(["bash", str(t / "scripts/d16_caches.sh"), *args], capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin", **env})
    return p.returncode, p.stdout + p.stderr


def test_caches_overrides_are_smoke_only(tmp_path):
    assert _caches(tmp_path, {}, ["train"])[0] == 2
    assert _caches(tmp_path, {"OUT_ROOT": "runs"})[0] == 5
    assert _caches(tmp_path, {"OUT_ROOT": "runs/scratch/../dets"})[0] == 5
    assert _caches(tmp_path, {"LIMIT": "3"})[0] == 5
    assert _caches(tmp_path, {"SEQS": "MOT17-02"})[0] == 5
    rc, out = _caches(tmp_path, {"OUT_ROOT": "runs/scratch/x", "LIMIT": "3"})
    assert rc == 2 and "data/mot17/train missing" in out                 # past the override checks


def test_caches_script_static():
    src = CACHES.read_text()
    assert "DATA=data/mot17/train" in src and "sportsmot" not in src
    assert 'build expensive "$ROOT/dets/mot17_train" ""' in src
    assert 'build "light $LM" "$ROOT/dets_light/mot17_train" "--model $LM"' in src
    assert "A=${2:?} B=${2:?}_check" in src and '$PY -m sdb.compare_dets "$A" "$B" --seqs $SEQS' in src
    assert 'echo "$A/$Q.npz"' in src                                     # manifest-format sha lines


# ---- static checks ----
def test_mot17_script_passes_the_three_literals_and_has_no_override():
    src = MOT.read_text()
    assert re.search(r"^pin_guard16 research/LEDGER\.md configs/d16_attempt\$NN\.json "
                     r"results/d16_dev_attempt\$NN\.csv \|\| exit \$\?$", src, re.M)
    assert re.search(r"^\. scripts/d16_pin_guard\.sh$", src, re.M)
    assert re.search(r"""^NN=\$\{1:\?[^}]*\}$""", src, re.M)
    assert re.search(r"""\[\[ "\$NN" =~ \^\[0-9\]\[0-9\]\$ \]\]""", src)
    env = set(re.findall(r"\$\{?(D16_[A-Z_]+)", src)) | set(re.findall(r"\b(D16_[A-Z_]+)=", src))
    assert env == {"D16_RESUME"}
    assert "LEDGER" not in re.sub(r"research/LEDGER\.md", "", src)
    assert "CFG=" not in src and "PIN_CHECK_ONLY" not in src
    g = GUARD.read_text()
    assert not re.search(r"\$\{?[A-Z_]*LEDGER", g) and "pinned for G-0035" in g and "G-0032" not in g
    assert "git_commit" in g and "carrier_config_sha256" in g
    assert "':(exclude)sdb/gate_stats.py'" in g
    assert len(re.findall(r"--tracker light --carrier-config configs/d10_attempt01\.json --light-dets \$LIGHT", src)) == 2
    assert len(re.findall(r"--tracker sot --carrier-config configs/d16_attempt\$NN\.json\n", src)) == 2
    arms = [m.group(1) for m in re.finditer(r"^run_arm runs/d16_mot17/(\w+) ", src, re.M)]
    assert arms == ["d10_A", "d10_B", "sot_A", "sot_B"]
    assert "D10=results/d16_mot17_d10.csv; SOT=results/d16_mot17_sot.csv" in src
    assert "DETS=runs/dets/mot17_train; LIGHT=runs/dets_light/mot17_train" in src
    assert "taskset -c 0-6,8-11" in src and "--workers 4" in src and "--schedules stride12" in src
    assert src.count("scripts/ab_check.sh") == 2 and "sdb.gate_stats" not in src   # no metric value
    for s in SEQS:
        assert s in src


def test_mot17_script_guards_before_any_data_access():
    src = MOT.read_text()
    g = src.index("pin_guard16 research/LEDGER.md")
    assert "git status --porcelain -- sdb scripts configs" in src
    assert src.index("git diff --quiet HEAD -- sdb scripts configs") > g
    for tok in ("data/mot17/train", "sha256sum configs", "run_arm runs", "ls data", "mkdir",
                "manifest_check data_manifest/README.md"):
        assert src.index(tok) > g, tok
    m = src.index("manifest_check data_manifest/README.md $DETS $LIGHT || exit $?")
    assert m > src.index("git status --porcelain -- sdb scripts configs")
    assert m < src.index("run_arm runs/d16_mot17/d10_A")


def test_attempt_script():
    att = ATTEMPT.read_text()
    g = att.index("git status --porcelain -- sdb")
    assert "git diff --quiet HEAD -- sdb" in att[:g + 60] and "exit 5" in att[g:g + 120]
    assert g < att.index("run() {") and g < att.index("PY=")
    assert att.count("--tracker sot --carrier-config $CFG") == 1 and "--light-dets" not in att
    assert "CFG=configs/d16_attempt$NN.json" in att
    assert "proxy-d16 $BASE $OUT" in att and "BASE=results/d15_dev_d10.csv" in att
    assert "OUT=results/d16_dev_attempt$NN.csv" in att and "C=runs/d16_dev/check" in att
    assert 'm.get("tracker")=="sot"' in att and 'm["dets_sha256"]==b["dets_sha256"]' in att
    assert "data/sportsmot/val" not in att and "mot17" not in att
    assert "taskset -c 0-6,8-11" in att and "--workers 4" in att and "D16_RESUME" in att
    assert "--schedules stride12" in att and "scripts/ab_check.sh" in att
    assert json.loads((ROOT / "configs/d16_attempt01.json").read_text()) == {
        "carrier": "sot", "model": "vit", "min_score": 0.0}
