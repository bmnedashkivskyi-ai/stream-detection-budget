"""D18 scripts: the pin guard of scripts/d18_mot17.sh (scripts/d18_pin_guard.sh) on a fixture repository,
the MOT17 cache check against data_manifest/README.md, and static checks of the scripts.

The guard is a shell function taking the ledger, config and attempt CSV paths as arguments; d18_mot17.sh
calls it with research/LEDGER.md, configs/d18_attemptNN.json and results/d18_dev_attemptNN.csv
written out and has no environment variable that redirects them."""
import hashlib
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUARD = ROOT / "scripts/d18_pin_guard.sh"
MOT = ROOT / "scripts/d18_mot17.sh"
ATTEMPT = ROOT / "scripts/d18_attempt.sh"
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
    (r / "configs/c.json").write_text('{"carrier": "lights", "light_at": [6]}\n')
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
        {"tracker": "lights", "git_commit": commit, "carrier_config_sha256": csha}))


def _guard(repo, ledger, cfg="configs/c.json", att="results/a.csv"):
    p = subprocess.run(["bash", "-c", f'set -euo pipefail; source "{GUARD}"; pin_guard18 "$1" "$2" "$3"',
                        "x", str(ledger), cfg, att], cwd=repo, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def _ledger(repo, body):
    p = repo / "LEDGER.md"
    p.write_text(body)
    return p


HEAD = ("## 2026-11-26 10:00 · Ruling · D18: configs/d18_attempt01.json pinned for G-0041, G-0042 "
        "and G-0044\n")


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
                        f"## 2026-11-26 · Decision · pinned for G-0041\n"
                        f"## 2026-11-26 · Ruling · pinned for G-0038\n")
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


# ---- cache_ms writer (function extracted from the script, fixtures only) ----
def test_write_cache_ms_on_fixtures_frame_one_excluded(tmp_path):
    import numpy as np
    fn = _fn(MOT, "write_cache_ms")
    rng = np.random.default_rng(3)
    want = ["seq,expensive_ms,light_ms"]
    for q in SEQS:
        v = []
        for d in ("dets", "dets_light"):
            (tmp_path / d).mkdir(exist_ok=True)
            ms = rng.uniform(3, 40, 20).astype(np.float32)
            ms[0] = 12345.0
            np.savez(tmp_path / d / f"{q}.npz", ms_per_frame=ms)
            v.append(float(np.mean(ms[1:].astype(np.float64))))
        want.append(f"{q},{v[0]!r},{v[1]!r}")
    p = subprocess.run(["bash", "-c", f'set -euo pipefail; PY="{ROOT}/.venv/bin/python"\n{fn}'
                        'write_cache_ms out.csv dets dets_light ' + " ".join(SEQS)],
                       cwd=tmp_path, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert (tmp_path / "out.csv").read_text().splitlines() == want


# ---- static checks ----
def test_mot17_script_passes_the_three_literals_and_has_no_override():
    src = MOT.read_text()
    assert re.search(r"^pin_guard18 research/LEDGER\.md configs/d18_attempt\$NN\.json "
                     r"results/d18_dev_attempt\$NN\.csv \|\| exit \$\?$", src, re.M)
    assert re.search(r"^\. scripts/d18_pin_guard\.sh$", src, re.M)
    assert re.search(r"""^NN=\$\{1:\?[^}]*\}$""", src, re.M)
    assert re.search(r"""\[\[ "\$NN" =~ \^\[0-9\]\[0-9\]\$ \]\]""", src)
    env = set(re.findall(r"\$\{?(D18_[A-Z_]+)", src)) | set(re.findall(r"\b(D18_[A-Z_]+)=", src))
    assert env == {"D18_RESUME"}
    assert "LEDGER" not in re.sub(r"research/LEDGER\.md", "", src)
    assert "CFG=" not in src and "PIN_CHECK_ONLY" not in src
    g = GUARD.read_text()
    assert not re.search(r"\$\{?[A-Z_]*LEDGER", g) and "pinned for G-0041" in g
    assert "G-0038" not in g and "G-0035" not in g
    assert "git_commit" in g and "carrier_config_sha256" in g
    assert "':(exclude)sdb/gate_stats.py'" in g
    assert len(re.findall(r"--tracker lights --carrier-config configs/d18_attempt\$NN\.json --light-dets \$LIGHT\n", src)) == 2
    assert len(re.findall(r"--tracker lk\n", src)) == 2
    arms = [m.group(1) for m in re.finditer(r"^run_arm runs/d18_mot17/(\w+) ", src, re.M)]
    assert arms == ["lk8_A", "lk8_B", "lights_A", "lights_B"]
    assert re.search(r"^run_arm runs/d18_mot17/lk8_\w \S+ stride8 56 --tracker lk$", src, re.M)
    assert len(re.findall(r"^run_arm runs/d18_mot17/lights_\w \S+ stride12 84 ", src, re.M)) == 2
    assert "LK8=results/d18_mot17_lk8.csv; LIGHTS=results/d18_mot17_lights.csv" in src
    assert "DETS=runs/dets/mot17_train; LIGHT=runs/dets_light/mot17_train" in src
    assert "taskset -c 0-6,8-11" in src and "--workers 4" in src and '--schedules "$sched"' in src
    assert src.count("scripts/ab_check.sh") == 2 and "sdb.gate_stats" not in src   # no metric value
    for s in SEQS:
        assert s in src


def test_mot17_script_guards_before_any_data_access_and_writes_cache_ms_after_checks():
    src = MOT.read_text()
    g = src.index("pin_guard18 research/LEDGER.md")
    assert "git status --porcelain -- sdb scripts configs" in src
    assert src.index("git diff --quiet HEAD -- sdb scripts configs") > g
    for tok in ("data/mot17/train", "sha256sum configs", "run_arm runs", "ls data", "mkdir",
                "manifest_check data_manifest/README.md", "write_cache_ms results", "z[\"ms_per_frame\"]"):
        assert src.index(tok) > g, tok
    m = src.index("manifest_check data_manifest/README.md $DETS $LIGHT || exit $?")
    assert m > src.index("git status --porcelain -- sdb scripts configs")
    w = src.index("write_cache_ms results/d18_mot17_cache_ms.csv $DETS $LIGHT $SEQS")
    assert w > m and src.count("write_cache_ms results") == 1 and src.count("d18_mot17_cache_ms.csv") >= 2
    assert src.index("np.load") > m and src.count("np.load") == 1       # the only cache read, after both checks
    assert w < src.index("run_arm runs/d18_mot17/lk8_A")
    assert not re.search(r"--force|SKIP|OVERRIDE", src)


def test_attempt_script():
    att = ATTEMPT.read_text()
    assert "git status --porcelain -- sdb configs" in att and "git diff --quiet HEAD -- sdb configs" in att
    g = att.index("git status --porcelain -- sdb")
    assert "git diff --quiet HEAD -- sdb" in att[:g + 60] and "exit 5" in att[g:g + 120]
    assert g < att.index("run() {") and g < att.index("PY=")
    assert att.count("--tracker lights --light-dets $LIGHT --carrier-config $CFG") == 1
    assert "LIGHT=runs/dets_light/sportsmot_train" in att and "DETS=runs/dets/sportsmot_train" in att
    assert "CFG=configs/d18_attempt$NN.json" in att
    assert "proxy-d18 $BASE $OUT" in att and "BASE=results/d10_dev_base.csv" in att
    assert "OUT=results/d18_dev_attempt$NN.csv" in att and "C=runs/d18_dev/check" in att
    assert 'm.get("tracker")=="lights"' in att and 'm["dets_sha256"]==b["dets_sha256"]' in att
    assert "data/sportsmot/val" not in att and "mot17" not in att and "d17" not in att
    assert "taskset -c 0-6,8-11" in att and "--workers 4" in att and "D18_RESUME" in att
    assert "--schedules stride12" in att and "scripts/ab_check.sh" in att
    assert json.loads((ROOT / "configs/d18_attempt01.json").read_text())["carrier"] == "lights"
