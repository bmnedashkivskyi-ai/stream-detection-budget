"""Static checks of scripts/d21_e2e.sh (D21, gate data: DanceTrack train2). The script is never run here."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "scripts/d21_e2e.sh"


def _src():
    return RUN.read_text()


def _code():
    return "\n".join(l for l in _src().splitlines() if not l.lstrip().startswith("#"))


def test_script_exists_and_is_executable():
    assert RUN.is_file() and RUN.stat().st_mode & 0o111
    assert _src().startswith("#!/usr/bin/env bash\n") and "set -euo pipefail" in _src()


def test_guard_literals_before_any_gate_data_access():
    s, code = _src(), _code()
    assert "Gate-committed · G-0049" in s and "research/LEDGER.md" in s
    assert "git status --porcelain -- sdb configs" in s and "git diff --quiet HEAD -- sdb configs" in s
    gi = code.index("Gate-committed")
    assert re.search(r"exit 5", code[gi:gi + 300])
    for tok in ("data/dancetrack/train2", "runs/dets/train2", "sha256sum", "REF10"):
        assert code.index(tok) > gi, tok
    # the smoke branch comes first, exits, and names no train2 path
    smoke = code[code.index('"${D21_SMOKE:-}" = 1'):gi]
    assert "exit 0" in smoke and "train2" not in smoke


def test_manifest_check_before_the_run_and_covers_both_caches():
    s = _src()
    m = s.index("manifest_check data_manifest/README.md runs/dets/train2 runs/dets_light/train2 || exit $?")
    assert s.index("git status --porcelain -- sdb") < m < s.index("-m sdb.e2e_time --data data/dancetrack/train2")
    assert "ls data/dancetrack/train2 | LC_ALL=C sort" in s and "-eq 20" in s


def test_gate_run_arguments():
    s = _src()
    assert "taskset -c 0-6,8-11 $PY -m sdb.e2e_time" in s and 'PY=".venv/bin/python -X faulthandler"' in s
    assert "REF10=runs/d20_train2/d10_A/stride12_p0" in s and "REF8=runs/d20_train2/lk8_A/stride8_p0" in s
    assert "--ref-d10 $REF10 --ref-lk8 $REF8" in s
    assert re.search(r'-eq 20 \]', s) and "must hold exactly 20 files" in s
    assert "OUT=results/d21_e2e_time.csv" in s
    assert "--dets runs/dets/train2 --light-dets runs/dets_light/train2 --carrier-config configs/d10_attempt01.json" in s
    assert "--seqs $SEQS" in s


def test_smoke_branch_arguments():
    s = _src()
    smoke = s[s.index('"${D21_SMOKE:-}" = 1'):s.index("Gate-committed", s.index('"${D21_SMOKE:-}" = 1'))]
    for tok in ("--data data/dancetrack/train1", "--seqs dancetrack0006 dancetrack0008",
                "--dets runs/dets/train1", "--light-dets runs/dets_light/train1", "--limit 200",
                "OUT=runs/scratch/d21_smoke.csv", "-eq 18", "taskset -c 0-6,8-11"):
        assert tok in smoke, tok
    assert "--ref-" not in smoke and "--resume" not in smoke


def test_row_count_and_checksum():
    s = _src()
    assert re.search(r'test "\$\(\(\$\(wc -l < "\$OUT"\)-1\)\)" -eq 180', s)
    assert "20 sequences x (3 + 3 + 3)" in s and 'sha256sum "$OUT"' in s


def test_only_variables_are_smoke_and_resume():
    s = _src()
    env = set(re.findall(r"\$\{?(D21_[A-Z_]+)", s)) | set(re.findall(r"\b(D21_[A-Z_]+)=", s))
    assert env == {"D21_SMOKE", "D21_RESUME"}
    assert 'D21_RESUME:-}" = 1' in s and "--resume" in s
    assert not re.search(r"--force|OVERRIDE|--limit \$|--ref-d10 \$\{", s)
    assert _code().count("--limit") == 1   # only in the smoke branch
