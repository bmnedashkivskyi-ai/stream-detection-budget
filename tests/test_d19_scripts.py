"""Static and fixture checks of scripts/d19_val.sh (D19, gate data: DanceTrack val). The script is never
run here; its manifest_check function is run on fixtures."""
import hashlib
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "scripts/d19_val.sh"
SEQS = [f"dancetrack{i:04d}" for i in range(41, 66)]


def _src():
    return VAL.read_text()


def _fn(name):
    m = re.search(rf"^{name}\(\) \{{.*?^\}}\n", _src(), re.S | re.M)
    assert m, name
    return m.group(0)


def test_script_exists_and_is_executable():
    assert VAL.is_file() and VAL.stat().st_mode & 0o111
    assert _src().startswith("#!/usr/bin/env bash\n") and "set -euo pipefail" in _src()


def test_guard_literals_before_any_data_access():
    s = _src()
    for lit in ("Gate-committed · $g", "G-0045 G-0046", "research/LEDGER.md", "git status --porcelain -- sdb",
                "git diff --quiet HEAD -- sdb"):
        assert lit in s, lit
    g = s.index("git status --porcelain -- sdb")
    assert g > s.index("Gate-committed")
    assert re.search(r'exit 5', s[s.index("Gate-committed"):g + 120])
    body = s[g:]
    # the first use of any val path or run is after every guard
    for tok in ("data/dancetrack/val", "runs/dets/val", "runs/dets_light/val", "mkdir", "ls data"):
        assert s.index(tok, s.index("set -euo pipefail")) > g or tok not in s[:g].replace("# ", ""), tok
    code = "\n".join(l for l in s.splitlines() if not l.startswith("#"))
    gi = code.index("git status --porcelain -- sdb")
    for tok in ("data/dancetrack/val", "runs/dets/val", "runs/dets_light/val", "mkdir", "sha256sum", "run_arm"):
        assert code.index(tok) > gi, tok


def test_manifest_check_before_any_run_and_covers_both_caches():
    s = _src()
    m = s.index("manifest_check data_manifest/README.md runs/dets/val runs/dets_light/val || exit $?")
    assert m < s.index("run_arm runs/")
    assert m > s.index("Gate-committed · G-0046") and m > s.index("git status --porcelain -- sdb")
    assert "data_manifest/README.md" in s and "sha256sum" in s
    assert 'ls data/dancetrack/val | LC_ALL=C sort' in s
    assert '-eq 25' in s


def test_pass_order_and_arguments():
    s = _src()
    arms = [m.group(1) for m in re.finditer(r"^run_arm runs/d19_val/(\w+) ", s, re.M)]
    assert arms == ["lk4_A", "lk4_B", "d10_A", "d10_B"]
    lk = re.findall(r"^run_arm runs/d19_val/lk4_(\w) (\S+) stride4 100 --tracker lk --dets runs/dets/val$", s, re.M)
    assert lk == [("A", "$LK4"), ("B", "$C/d19_val_lk4_B.csv")]
    assert "LK4=results/d19_val_lk4.csv; D10=results/d19_val_d10.csv" in s
    d10 = re.findall(r"^run_arm runs/d19_val/d10_(\w) (\S+) stride12 300 --tracker light "
                     r"--dets runs/dets/val --light-dets runs/dets_light/val --carrier-config configs/d10_attempt01\.json$", s, re.M)
    assert d10 == [("A", "$D10"), ("B", "$C/d19_val_d10_B.csv")]
    assert "C=runs/d19_val/check" in s
    assert "taskset -c 0-6,8-11" in s and "--workers 4" in s and "--data data/dancetrack/val" in s
    assert '--schedules "$sched"' in s and "--seqs $SEQS" in s
    assert s.count("scripts/ab_check.sh") == 2 and "sdb.gate_stats" not in s   # no metric value printed


def test_resume_is_the_only_override_and_no_bypass_flags():
    s = _src()
    env = set(re.findall(r"\$\{?(D19_[A-Z_]+)", s)) | set(re.findall(r"\b(D19_[A-Z_]+)=", s))
    assert env == {"D19_RESUME"}
    assert 'D19_RESUME:-}" = 1' in s and "--resume" in s and "fingerprint.json" in s
    assert not re.search(r"--force|SKIP|OVERRIDE|PIN_CHECK_ONLY", s)
    assert "LEDGER" not in re.sub(r"research/LEDGER\.md", "", s)


def test_row_checks_and_mismatch_exits_nonzero():
    s = _src()
    assert re.search(r'test "\$\(\(\$\(wc -l < "\$out"\)-1\)\)" -eq "\$rows"', s)
    assert " 100 " in s and " 300 " in s
    assert "exit 1" in s and "exit 6" in s      # row/ meta mismatch
    assert "dets_sha256" in s and "light_dets_sha256" in s


def test_manifest_check_on_fixtures(tmp_path):
    lines = []
    for d in ("runs/dets/val", "runs/dets_light/val"):
        (tmp_path / d).mkdir(parents=True)
        for q in SEQS:
            f = tmp_path / d / f"{q}.npz"
            f.write_bytes(f"{d}{q}".encode())
            lines.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {d}/{q}.npz")
    man = tmp_path / "README.md"

    def run():
        p = subprocess.run(["bash", "-c", f'set -euo pipefail; SEQS="{" ".join(SEQS)}"\n{_fn("manifest_check")}'
                            'manifest_check "$1" runs/dets/val runs/dets_light/val', "x", str(man)],
                           cwd=tmp_path, capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr
    man.write_text("# manifest\n\n```\n" + "\n".join(lines) + "\n```\n")
    assert run() == (0, "")
    man.write_text("\n".join(lines[:-1]) + "\n")
    rc, out = run()
    assert rc == 7 and "runs/dets_light/val/dancetrack0065.npz" in out
    man.write_text("\n".join(lines + [lines[0]]) + "\n")
    assert run()[0] == 7
    man.write_text("\n".join(lines) + "\n")
    (tmp_path / "runs/dets/val/dancetrack0050.npz").write_bytes(b"changed")
    rc, out = run()
    assert rc == 7 and "dancetrack0050.npz sha256" in out
    (tmp_path / "runs/dets/val/dancetrack0050.npz").unlink()
    rc, out = run()
    assert rc == 7 and "missing" in out
