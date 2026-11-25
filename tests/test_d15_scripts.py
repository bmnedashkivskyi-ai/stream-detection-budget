"""D15 scripts: the pin guard of scripts/d15_val.sh (scripts/d15_pin_guard.sh) on a fixture repository,
the metric-column equality check of d15_base.sh / d15_val.sh, and static checks of the scripts.

The guard is a shell function taking the ledger, config and attempt CSV paths as arguments; d15_val.sh
calls it with research/LEDGER.md, configs/d15_attemptNN.json and results/d15_dev_attemptNN.csv
written out and has no environment variable that redirects them."""
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUARD = ROOT / "scripts/d15_pin_guard.sh"
VAL = ROOT / "scripts/d15_val.sh"
BASE = ROOT / "scripts/d15_base.sh"
ATTEMPT = ROOT / "scripts/d15_attempt.sh"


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
    (r / "configs/c.json").write_text('{"carrier": "lightb"}\n')
    (r / "results").mkdir()
    _git(r, "init", "-q")
    _git(r, "add", "-A")
    _git(r, "commit", "-qm", "one")
    c = _git(r, "rev-parse", "HEAD")
    _meta(r, c, _sha(r))
    return r


def _sha(repo):
    return hashlib.sha256((repo / "configs/c.json").read_bytes()).hexdigest()


def _meta(repo, commit, csha):
    (repo / "results/a.csv").write_text("schedule\n")
    (repo / "results/a.csv.meta.json").write_text(json.dumps(
        {"tracker": "lightb", "git_commit": commit, "carrier_config_sha256": csha}))


def _guard(repo, ledger, cfg="configs/c.json", att="results/a.csv"):
    p = subprocess.run(["bash", "-c", f'set -euo pipefail; source "{GUARD}"; pin_guard15 "$1" "$2" "$3"',
                        "x", str(ledger), cfg, att], cwd=repo, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def _ledger(repo, body):
    p = repo / "LEDGER.md"
    p.write_text(body)
    return p


HEAD = ("## 2026-11-25 10:00 · Ruling · D15: configs/d15_attempt01.json pinned for G-0032, G-0033 "
        "and G-0034\n")


def _c(repo):
    return json.loads((repo / "results/a.csv.meta.json").read_text())["git_commit"]


def test_guard_passes_with_heading_sha_and_meta_commit(repo):
    c = _c(repo)
    led = _ledger(repo, f"## other\nx\n{HEAD}config sha256 {_sha(repo)}, commit {c}\n## next\ny\n")
    rc, out = _guard(repo, led)
    assert rc == 0, out
    assert _sha(repo) in out and c in out


def test_guard_passes_when_head_moved_outside_sdb(repo):
    c = _c(repo)
    (repo / "README").write_text("later\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "docs only")
    assert _guard(repo, _ledger(repo, f"{HEAD}{_sha(repo)} {c}\n"))[0] == 0


def test_guard_refuses_without_pin_heading(repo):
    c = _c(repo)
    led = _ledger(repo, f"## 2026-11-25 · Ruling · something else\n{_sha(repo)} {c}\n"
                        f"## 2026-11-25 · Decision · pinned for G-0032\n"
                        f"## 2026-11-25 · Ruling · pinned for G-0029\n")
    rc, out = _guard(repo, led)
    assert rc == 5 and "no pin Ruling" in out


def test_guard_refuses_when_config_sha_not_quoted_in_the_pin_entry(repo):
    c = _c(repo)
    led = _ledger(repo, f"## a\n{_sha(repo)}\n{HEAD}commit {c}\n")
    rc, out = _guard(repo, led)
    assert rc == 5 and "not quoted" in out


def test_guard_refuses_when_the_meta_commit_is_not_quoted(repo):
    rc, out = _guard(repo, _ledger(repo, f"{HEAD}{_sha(repo)}\n"))
    assert rc == 5 and "does not quote" in out
    other = _git(repo, "rev-parse", "HEAD^{tree}")       # some other 40-hex value
    rc, out = _guard(repo, _ledger(repo, f"{HEAD}{_sha(repo)} {other}\n"))
    assert rc == 5 and "does not quote" in out


def test_guard_ignores_commit_that_is_part_of_a_longer_hex_run(repo):
    c = _c(repo)
    assert _guard(repo, _ledger(repo, f"{HEAD}{_sha(repo)} {c}0\n"))[0] == 5
    assert _guard(repo, _ledger(repo, f"{HEAD}{_sha(repo)} a{c}\n"))[0] == 5


def test_guard_refuses_when_meta_config_sha_differs(repo):
    c = _c(repo)
    _meta(repo, c, "0" * 64)
    rc, out = _guard(repo, _ledger(repo, f"{HEAD}{_sha(repo)} {c}\n"))
    assert rc == 5 and "carrier_config_sha256" in out


def test_guard_refuses_unknown_or_malformed_meta_commit(repo):
    _meta(repo, "a" * 40, _sha(repo))
    rc, out = _guard(repo, _ledger(repo, f"{HEAD}{_sha(repo)} {'a' * 40}\n"))
    assert rc == 5 and "not found" in out
    _meta(repo, "HEAD", _sha(repo))
    rc, out = _guard(repo, _ledger(repo, f"{HEAD}{_sha(repo)} HEAD\n"))
    assert rc == 5 and "git_commit" in out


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


# ---- the OC-117 / dev-base equality check (metric columns only, no values printed) ----
COLS = ["schedule", "phase", "seq", "calls", "frames", "HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW",
        "config_sha256"]


def _eq_fn(script):
    m = re.search(r"^eq_check\(\) \{.*?^\}\n", script.read_text(), re.S | re.M)
    assert m, script
    return m.group(0)


def _csv(path, n=4, hota="61.25", sha=""):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        for i in range(n):
            w.writerow(dict(schedule="stride12", phase=i, seq="v_a", calls=3, frames=30, HOTA=hota,
                            DetA="1.5", AssA="2.5", MOTA="3.5", IDF1="4.5", IDSW=7, config_sha256=sha))
    return path


def _eq(tmp_path, a, b):
    fn = _eq_fn(BASE)
    p = subprocess.run(["bash", "-c", f'set -euo pipefail; PY="{ROOT}/.venv/bin/python"\n{fn}eq_check "$1" "$2"',
                        "x", str(a), str(b)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return p.stdout


def test_eq_check_is_the_same_function_in_base_and_val():
    assert _eq_fn(BASE) == _eq_fn(VAL)


def test_eq_check_prints_equal_or_the_differing_row_count_only(tmp_path):
    a = _csv(tmp_path / "a.csv")
    assert _eq(tmp_path, a, _csv(tmp_path / "b.csv")) == "equal\n"
    assert _eq(tmp_path, a, _csv(tmp_path / "s.csv", sha="ab")) == "equal\n"   # not a metric column
    out = _eq(tmp_path, a, _csv(tmp_path / "c.csv", hota="61.26"))
    assert out == "differ 4\n" and "61" not in out
    assert _eq(tmp_path, a, _csv(tmp_path / "d.csv", n=3)) == "differ 1\n"


# ---- static checks ----
def test_val_script_passes_the_three_literals_and_has_no_override():
    src = VAL.read_text()
    assert re.search(r"^pin_guard15 research/LEDGER\.md configs/d15_attempt\$NN\.json "
                     r"results/d15_dev_attempt\$NN\.csv \|\| exit \$\?$", src, re.M)
    assert re.search(r"^\. scripts/d15_pin_guard\.sh$", src, re.M)
    assert re.search(r"""^NN=\$\{1:\?[^}]*\}$""", src, re.M)
    assert re.search(r"""\[\[ "\$NN" =~ \^\[0-9\]\[0-9\]\$ \]\]""", src)
    env = set(re.findall(r"\$\{?(D15_[A-Z_]+)", src)) | set(re.findall(r"\b(D15_[A-Z_]+)=", src))
    assert env == {"D15_RESUME"}
    assert "LEDGER" not in re.sub(r"research/LEDGER\.md", "", src)
    assert "CFG=" not in src and "PIN_CHECK_ONLY" not in src
    g = GUARD.read_text()
    assert not re.search(r"\$\{?[A-Z_]*LEDGER", g) and "pinned for G-0032" in g
    assert "git_commit" in g and "carrier_config_sha256" in g
    assert "':(exclude)sdb/gate_stats.py'" in g
    assert len(re.findall(r"--tracker light --carrier-config configs/d10_attempt01\.json", src)) == 2
    assert len(re.findall(r"--tracker lightb --carrier-config configs/d15_attempt\$NN\.json", src)) == 2
    arms = [m.group(1) for m in re.finditer(r"^run_arm runs/d15_val/(\w+) ", src, re.M)]
    assert arms == ["d10_A", "d10_B", "lightb_A", "lightb_B"]
    assert "results/d15_val_d10.csv" in src and "results/d15_val_lightb.csv" in src
    assert "results/d10_val_gate.csv" in src and "taskset -c 0-6,8-11" in src and "--workers 4" in src
    assert src.count("scripts/ab_check.sh") == 2


def test_val_script_guards_before_any_data_access():
    src = VAL.read_text()
    g = src.index("pin_guard15 research/LEDGER.md")
    assert "git status --porcelain -- sdb scripts configs" in src
    assert src.index("git diff --quiet HEAD -- sdb scripts configs") > g
    for tok in ("data/sportsmot/val", "sha256sum configs", "run_arm runs", "ls data", "mkdir",
                "eq_check results"):
        assert src.index(tok) > g, tok


def test_attempt_and_base_scripts():
    att, base = ATTEMPT.read_text(), BASE.read_text()
    g = att.index("git status --porcelain -- sdb")
    assert "git diff --quiet HEAD -- sdb" in att[:g + 60] and "exit 5" in att[g:g + 120]
    assert g < att.index("run() {") and g < att.index("PY=")
    assert att.count("--tracker lightb") == 1 and "--light-dets $LIGHT" in att
    assert "proxy-d15 $BASE $OUT" in att and "BASE=results/d15_dev_d10.csv" in att
    assert "data/sportsmot/val" not in att and "data/sportsmot/val" not in base
    assert re.search(r"--tracker light --carrier-config configs/d10_attempt01\.json", base)
    assert "results/d15_dev_d10.csv" in base and "results/d10_dev_attempt01.csv" in base
    assert "eq_check results/d15_dev_d10.csv results/d10_dev_attempt01.csv" in base
    for s in (att, base):
        assert "taskset -c 0-6,8-11" in s and "--workers 4" in s and "D15_RESUME" in s
        assert "--schedules stride12" in s and "scripts/ab_check.sh" in s
    assert json.loads((ROOT / "configs/d15_attempt01.json").read_text()) == {
        "carrier": "lightb", "light_model": "mobilenet_v3_large_fpn", "light_score": 0.5,
        "snap_iou": 0.5, "snap": "replace", "amb_iou": 0.3, "bg_tol": 1.0, "fg_min": 0.25}


# ---- fix round 1 ----
def test_guard_refuses_two_pin_rulings(repo):
    c = _c(repo)
    other = _git(repo, "rev-parse", "HEAD^{tree}")
    # sha in one matching entry, the commit in another: refused, not concatenated
    led = _ledger(repo, f"{HEAD}{_sha(repo)} {other}\n## x\ny\n{HEAD}commit {c}\n")
    rc, out = _guard(repo, led)
    assert rc == 5 and "exactly one" in out
    led = _ledger(repo, f"{HEAD}{_sha(repo)} {c}\n{HEAD}{_sha(repo)} {c}\n")
    assert _guard(repo, led)[0] == 5


def _cache_check_code():
    line = next(ln for ln in VAL.read_text().splitlines() if "hashlib" in ln and ln.startswith("$PY -c '"))
    return line[len("$PY -c '"):line.rindex("' \\")]


def test_val_script_checks_cache_shas_against_the_reference_meta_before_any_run():
    src = VAL.read_text()
    i = src.index("light_dets_sha256 of $REF.meta.json (before any run)")
    assert src.index("$REF $DETS $LIGHT $SEQS") < i < src.index("run_arm runs/d15_val/d10_A")
    assert src.index("REF=results/d10_val_gate.csv") < src.index("$REF $DETS $LIGHT $SEQS")
    assert src.index("pin_guard15 research/LEDGER.md") < src.index("$REF $DETS $LIGHT $SEQS")
    assert src.count("light_dets_sha256") >= 3                # post-run meta check kept


def test_val_cache_check_code_on_fixtures(tmp_path):
    code = _cache_check_code()
    d, l = tmp_path / "d", tmp_path / "l"
    d.mkdir(); l.mkdir()
    seqs = ["s1", "s2"]
    for q in seqs:
        (d / f"{q}.npz").write_bytes(b"d" + q.encode())
        (l / f"{q}.npz").write_bytes(b"l" + q.encode())
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    meta = {"dets_sha256": {q: sha(d / f"{q}.npz") for q in seqs},
            "light_dets_sha256": {q: sha(l / f"{q}.npz") for q in seqs}}
    ref = tmp_path / "ref.csv"

    def run(m):
        (tmp_path / "ref.csv.meta.json").write_text(json.dumps(m))
        return subprocess.run([str(ROOT / ".venv/bin/python"), "-c", code, str(ref), str(d), str(l), *seqs],
                              capture_output=True).returncode
    assert run(meta) == 0
    assert run({**meta, "light_dets_sha256": {**meta["light_dets_sha256"], "s2": "0" * 64}}) == 1
    assert run({**meta, "dets_sha256": {"s1": meta["dets_sha256"]["s1"]}}) == 1
