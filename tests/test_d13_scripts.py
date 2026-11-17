"""D13 scripts: the pin guard of scripts/d13_val.sh (scripts/d13_pin_guard.sh), tested on fixtures.

The guard is a shell function taking the ledger path as an argument; d13_val.sh calls it with
research/LEDGER.md hard-coded and has no environment variable that redirects the ledger."""
import hashlib
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUARD = ROOT / "scripts/d13_pin_guard.sh"
VAL = ROOT / "scripts/d13_val.sh"


def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True,
                          env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
                               "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
                               "PATH": "/usr/bin:/bin", "HOME": str(cwd)}).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    (r / "sdb").mkdir(parents=True)
    (r / "sdb/a.py").write_text("x = 1\n")
    (r / "configs").mkdir()
    (r / "configs/c.json").write_text('{"carrier": "lkb"}\n')
    _git(r, "init", "-q")
    _git(r, "add", "-A")
    _git(r, "commit", "-qm", "one")
    return r


def _guard(repo, ledger, cfg="configs/c.json"):
    p = subprocess.run(["bash", "-c", f'set -euo pipefail; source "{GUARD}"; pin_guard "$1" "$2"', "x", str(ledger), cfg],
                       cwd=repo, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def _ledger(repo, body):
    p = repo / "LEDGER.md"
    p.write_text(body)
    return p


def _sha(repo):
    return hashlib.sha256((repo / "configs/c.json").read_bytes()).hexdigest()


HEAD = "## 2026-11-17 10:00 · Ruling · D13 attempt 03 pinned for G-0026 (bg_tol 1.0)\n"


def test_guard_passes_with_heading_sha_and_commit_with_same_sdb_tree(repo):
    c = _git(repo, "rev-parse", "HEAD")
    led = _ledger(repo, f"## other\nx\n{HEAD}config sha256 {_sha(repo)}, commit {c}\n## next\ny\n")
    rc, out = _guard(repo, led)
    assert rc == 0, out
    assert _sha(repo) in out and c in out


def test_guard_passes_when_head_moved_but_sdb_tree_is_the_same(repo):
    c = _git(repo, "rev-parse", "HEAD")
    (repo / "README").write_text("later\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "docs only")
    led = _ledger(repo, f"{HEAD}{_sha(repo)} {c}\n")
    assert _guard(repo, led)[0] == 0


def test_guard_refuses_without_pin_heading(repo):
    c = _git(repo, "rev-parse", "HEAD")
    led = _ledger(repo, f"## 2026-11-17 · Ruling · something else\n{_sha(repo)} {c}\n"
                        f"## 2026-11-17 · Decision · pinned for G-0026\n")
    rc, out = _guard(repo, led)
    assert rc == 5 and "no pin Ruling" in out


def test_guard_refuses_when_config_sha_not_quoted_in_the_pin_entry(repo):
    c = _git(repo, "rev-parse", "HEAD")
    # the sha is quoted, but in another entry
    led = _ledger(repo, f"## a\n{_sha(repo)}\n{HEAD}commit {c}\n")
    rc, out = _guard(repo, led)
    assert rc == 5 and "not quoted" in out


def test_guard_refuses_without_a_commit(repo):
    led = _ledger(repo, f"{HEAD}{_sha(repo)}\n")
    rc, out = _guard(repo, led)
    assert rc == 5 and "40-hex" in out


def test_guard_refuses_unknown_commit(repo):
    led = _ledger(repo, f"{HEAD}{_sha(repo)} {'a' * 40}\n")
    rc, out = _guard(repo, led)
    assert rc == 5 and "not found" in out


def test_guard_refuses_when_sdb_tree_differs_from_pinned_commit(repo):
    c = _git(repo, "rev-parse", "HEAD")
    (repo / "sdb/a.py").write_text("x = 2\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "sdb changed")
    led = _ledger(repo, f"{HEAD}{_sha(repo)} {c}\n")
    rc, out = _guard(repo, led)
    assert rc == 5 and "sdb/ differs" in out


def test_guard_refuses_missing_config(repo):
    c = _git(repo, "rev-parse", "HEAD")
    led = _ledger(repo, f"{HEAD}{_sha(repo)} {c}\n")
    rc, out = _guard(repo, led, cfg="configs/none.json")
    assert rc == 2 and "missing" in out


def test_guard_ignores_commit_that_is_part_of_a_longer_hex_run(repo):
    c = _git(repo, "rev-parse", "HEAD")
    led = _ledger(repo, f"{HEAD}{_sha(repo)} {c}0\n")
    assert _guard(repo, led)[0] == 5


def test_val_script_hardcodes_the_ledger_and_has_no_env_override():
    src = VAL.read_text()
    assert re.search(r"pin_guard\s+research/LEDGER\.md\s", src)
    env = set(re.findall(r"\$\{?(D13_[A-Z_]+)", src)) | set(re.findall(r"\b(D13_[A-Z_]+)=", src))
    assert env == {"D13_RESUME"}
    assert "LEDGER" not in re.sub(r"research/LEDGER\.md", "", src)
    assert "PIN_CHECK_ONLY" not in src
    assert not re.search(r"\$\{?[A-Z_]*LEDGER", GUARD.read_text())    # the guard reads no variable
    assert "pinned for G-0026" in GUARD.read_text()
    assert "--tracker lkb" in VAL.read_text()
    assert (ROOT / "scripts/d13_attempt.sh").read_text().count("--tracker lkb") == 1


def test_attempt_script_refuses_dirty_sdb_before_the_first_run():
    src = (ROOT / "scripts/d13_attempt.sh").read_text()
    g = src.index('git status --porcelain -- sdb')
    assert "git diff --quiet HEAD -- sdb" in src[:g + 60] and "exit 5" in src[g:g + 120]
    assert g < src.index("run runs/") and g < src.index("run() {") and g < src.index("PY=")
