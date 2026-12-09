"""Static checks of scripts/d22_oracle.sh (D22 call-timing oracle on DanceTrack train1). Never run here."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "scripts/d22_oracle.sh"


def _src():
    return RUN.read_text()


def _code():
    return "\n".join(l for l in _src().splitlines() if not l.lstrip().startswith("#"))


def test_script_exists_and_is_executable():
    assert RUN.is_file() and RUN.stat().st_mode & 0o111
    assert _src().startswith("#!/usr/bin/env bash\n") and "set -euo pipefail" in _src()


def test_guard_literals_before_any_data_access():
    s, code = _src(), _code()
    assert "Direction-opened · D22:" in s and "research/LEDGER.md" in s
    assert "git status --porcelain -- sdb configs" in s and "git diff --quiet HEAD -- sdb configs" in s
    gi = code.index("Direction-opened")
    assert re.search(r"exit 5", code[gi:gi + 300])
    for tok in ("data/dancetrack", "mkdir", "sha256sum", "sdb.", "rm -rf"):
        assert code.index(tok) > gi, tok
    assert "ls data/dancetrack/train1 | LC_ALL=C sort" in s and "-eq 20" in s


def test_sha_check_before_first_run():
    code = _code()
    chk = code.index("sha256sum -c --quiet data_manifest/d22_train1_dets.sha256")
    assert chk < code.index("sdb.oracle") and chk < code.index("sdb.run_schedules")
    smoke = code.index("sha256sum -c --quiet -")
    assert "dancetrack0027" in code[smoke - 200:smoke] and smoke < code.index("sdb.oracle")


def test_pass_order_and_arguments():
    s = _code()
    assert s.index("oracle_pass $R/oracle_A") < s.index("oracle_pass $C/oracle_B") < s.index("diff -r $R/oracle_A")
    assert s.index("diff -r $R/oracle_A") < s.index("run_arm $R/stride_A")
    assert (s.index("run_arm $R/stride_A") < s.index("run_arm $R/stride_B")
            < s.index("run_arm $R/oracle_arms_A") < s.index("run_arm $R/oracle_arms_B"))
    assert "R=runs/d22" in s and "C=$R/check" in s
    assert "exit 3" in s
    assert "--tracker lk --dets $DETS" in s and "DETS=runs/dets/train1" in s
    assert "--schedules stride8 stride12 stride16" in s
    assert "--schedules oracle8 oracle12 oracle16" in s
    assert "--oracle-calls $SCH" in s and "SCH=$RES/d22_oracle_schedules.json" in s
    assert "SUM=$RES/d22_oracle_summary.csv" in s and "OUT_S=$RES/d22_stride_dev.csv" in s
    assert "OUT_O=$RES/d22_oracle_dev.csv" in s and "RES=results" in s and "cp $R/oracle_A/meta.json $SUM.meta.json" in s
    assert s.count("scripts/ab_check.sh") == 2
    assert "--gmax 64 --budgets 8 12 16" in s


def test_row_counts_and_smoke():
    s = _src()
    for tok in (" 720", " 60", " 36", " 3"):
        assert tok in s
    assert re.search(r'test "\$\(\(\$\(wc -l < "\$out"\)-1\)\)" -eq "\$rows"', s)
    assert 'D22_SMOKE:-}" = 1' in s and "runs/scratch/d22_smoke" in s and "dancetrack0027" in s


def test_workers_taskset_python():
    s = _src()
    assert "--workers 4" in s and "taskset -c 0-6,8-11" in s and ".venv/bin/python -X faulthandler" in s
    assert "runs/d22" in s and ".log" in s
    assert "--workers 8" not in s


def test_only_resume_and_smoke_overrides_and_no_bypass():
    s = _src()
    env = set(re.findall(r"\$\{?(D22_[A-Z_]+)", s)) | set(re.findall(r"\b(D22_[A-Z_]+)=", s))
    assert env == {"D22_RESUME", "D22_SMOKE"}
    assert 'D22_RESUME:-}" = 1' in s and "--resume" in s and "fingerprint.json" in s
    assert not re.search(r"--force|SKIP|OVERRIDE", s)
    assert "LEDGER" not in re.sub(r"research/LEDGER\.md", "", s)


def test_prints_no_metric_only_checksums():
    s = _src()
    assert "sha256sum $OUT_S $OUT_O $SUM $SCH $SUM.meta.json" in s
    assert "sdb.oracle_report" not in s and "HOTA" not in s


def test_pass1_resume_branch():
    code = _code()
    assert "pass1_done()" in code and "D22_RESUME" in code[code.index("pass1_done()"):]
    for tok in ("$R/oracle_A/meta.json", "$C/oracle_B/meta.json", "diff -r -q $R/oracle_A $C/oracle_B",
                "cmp -s $R/oracle_A/summary.csv $SUM", "cmp -s $R/oracle_A/schedules.json $SCH",
                "cmp -s $R/oracle_A/meta.json $SUM.meta.json"):
        assert tok in code, tok
    i = code.index("pass1_done()")
    assert i < code.index("oracle_pass $R/oracle_A")
    assert "if pass1_done; then" in code and "else" in code
    assert "diff -r $R/oracle_A $C/oracle_B ||" in code and "exit 3" in code
