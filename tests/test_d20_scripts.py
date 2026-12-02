"""Static and fixture checks of scripts/d20_caches.sh and scripts/d20_train2.sh (D20, gate data: DanceTrack
train2). The scripts are never run here; shell functions are run on fixtures."""
import hashlib
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "scripts/d20_train2.sh"
CAC = ROOT / "scripts/d20_caches.sh"
SEQS = [f"dancetrack{i:04d}" for i in range(52, 72)]


def _src(p=RUN):
    return p.read_text()


def _code(p):
    return "\n".join(l for l in _src(p).splitlines() if not l.lstrip().startswith("#"))


def _fn(name, p=RUN):
    m = re.search(rf"^{name}\(\) \{{.*?^\}}\n", _src(p), re.S | re.M)
    assert m, name
    return m.group(0)


def test_scripts_exist_and_are_executable():
    for p in (RUN, CAC):
        assert p.is_file() and p.stat().st_mode & 0o111
        assert _src(p).startswith("#!/usr/bin/env bash\n") and "set -euo pipefail" in _src(p)


def test_guard_literals_before_any_data_access():
    for p in (RUN, CAC):
        s = _src(p)
        assert "Gate-committed · $g" in s and "G-0047 G-0048" in s and "research/LEDGER.md" in s
        code = _code(p)
        gi = code.index("Gate-committed")
        assert re.search(r"exit 5", code[gi:gi + 300])
        for tok in ("data/dancetrack/train2", "mkdir", "sha256sum", "sdb."):
            if tok in code:
                assert code.index(tok) > gi, (p.name, tok)
    s = _src(RUN)
    assert "git status --porcelain -- sdb configs" in s and "git diff --quiet HEAD -- sdb configs" in s


def test_run_manifest_check_before_any_run_and_covers_both_caches():
    s = _src(RUN)
    m = s.index("manifest_check data_manifest/README.md runs/dets/train2 runs/dets_light/train2 || exit $?")
    assert m < s.index("run_arm runs/") and m > s.index("git status --porcelain -- sdb")
    assert "ls data/dancetrack/train2 | LC_ALL=C sort" in s and "-eq 20" in s


def test_run_pass_order_and_arguments():
    s = _src(RUN)
    arms = [m.group(1) for m in re.finditer(r"^run_arm runs/d20_train2/(\w+) ", s, re.M)]
    assert arms == ["lk8_A", "lk8_B", "d10_A", "d10_B"]
    lk = re.findall(r"^run_arm runs/d20_train2/lk8_(\w) (\S+) stride8 160 --tracker lk --dets runs/dets/train2$", s, re.M)
    assert lk == [("A", "$LK8"), ("B", "$C/d20_train2_lk8_B.csv")]
    assert "LK8=results/d20_train2_lk8.csv; D10=results/d20_train2_d10.csv" in s
    d10 = re.findall(r"^run_arm runs/d20_train2/d10_(\w) (\S+) stride12 240 --tracker light "
                     r"--dets runs/dets/train2 --light-dets runs/dets_light/train2 "
                     r"--carrier-config configs/d10_attempt01\.json$", s, re.M)
    assert d10 == [("A", "$D10"), ("B", "$C/d20_train2_d10_B.csv")]
    assert "C=runs/d20_train2/check" in s
    assert "taskset -c 0-6,8-11" in s and "--workers 4" in s and "--data data/dancetrack/train2" in s
    assert '--schedules "$sched"' in s and "--seqs $SEQS" in s
    assert s.count("scripts/ab_check.sh") == 2 and "sdb.gate_stats" not in s


def test_run_resume_is_the_only_override_and_no_bypass_flags():
    s = _src(RUN)
    env = set(re.findall(r"\$\{?(D20_[A-Z_]+)", s)) | set(re.findall(r"\b(D20_[A-Z_]+)=", s))
    assert env == {"D20_RESUME"}
    assert 'D20_RESUME:-}" = 1' in s and "--resume" in s and "fingerprint.json" in s
    assert not re.search(r"--force|SKIP|OVERRIDE|PIN_CHECK_ONLY", s)
    assert "LEDGER" not in re.sub(r"research/LEDGER\.md", "", s)


def test_run_row_checks_and_mismatch_exits_nonzero():
    s = _src(RUN)
    assert re.search(r'test "\$\(\(\$\(wc -l < "\$out"\)-1\)\)" -eq "\$rows"', s)
    assert " 160 " in s and " 240 " in s and "exit 1" in s and "exit 6" in s
    assert "dets_sha256" in s and "light_dets_sha256" in s and "carrier_config_sha256" in s


def test_cache_script_details():
    s, c = _src(CAC), _code(CAC)
    assert "data/dancetrack/train2" in s and "runs/dets/train2" in s and "runs/dets_light/train2" in s
    assert "mobilenet_v3_large_fpn" in s and "sdb.compare_dets" in s and "sha256sum" in s
    assert "ls \"$DATA\" | LC_ALL=C sort" in s or "ls data/dancetrack/train2 | LC_ALL=C sort" in s
    assert "-eq 20" in s
    env = set(re.findall(r"\$\{(\w+)[:\-}]", s))
    assert {"LIMIT", "OUT_ROOT", "DETERMINISTIC", "SEQS"} <= env
    assert not re.search(r"--force|SKIP|OVERRIDE", s)
    assert "d10_caches" not in c.replace("d20_caches", "")


def _cache_guard_run(tmp_path, env):
    """Run the cache script in a fixture repo copy up to its guards (fake ledger, fake data dir)."""
    (tmp_path / "scripts").mkdir(exist_ok=True)
    (tmp_path / "scripts/d20_caches.sh").write_text(_src(CAC))
    (tmp_path / "research").mkdir(exist_ok=True)
    (tmp_path / "research/LEDGER.md").write_text("## x Gate-committed · G-0047\n## y Gate-committed · G-0048\n")
    d = tmp_path / "data/dancetrack/train2"
    for q in SEQS:
        (d / q).mkdir(parents=True, exist_ok=True)
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    fake = tmp_path / ".venv/bin"
    fake.mkdir(parents=True, exist_ok=True)
    (fake / "python").write_text("#!/bin/sh\necho FAKE \"$@\"\n")
    (fake / "python").chmod(0o755)
    p = subprocess.run(["bash", "scripts/d20_caches.sh"], cwd=tmp_path, capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin", **env})
    return p.returncode, p.stdout + p.stderr


def test_cache_script_seqs_override_refused_outside_smoke(tmp_path):
    rc, out = _cache_guard_run(tmp_path, {"SEQS": "dancetrack0057"})
    assert rc != 0 and "SEQS" in out
    rc, out = _cache_guard_run(tmp_path, {"SEQS": "dancetrack0057", "LIMIT": "2"})
    assert rc != 0
    rc, out = _cache_guard_run(tmp_path, {"SEQS": "dancetrack0057", "OUT_ROOT": "runs/scratch"})
    assert rc != 0


def test_cache_script_seqs_override_allowed_in_smoke_and_20_required_otherwise(tmp_path):
    rc, out = _cache_guard_run(tmp_path, {"SEQS": "dancetrack0057 dancetrack0069", "LIMIT": "2",
                                          "OUT_ROOT": "runs/scratch"})
    assert rc != 5 and "sequences=2" in out and "refusing" not in out   # past the guards (fake python makes no files)


def test_cache_script_refuses_without_ledger_headings(tmp_path):
    (tmp_path / "research").mkdir()
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/d20_caches.sh").write_text(_src(CAC))
    (tmp_path / "research/LEDGER.md").write_text("## x Gate-committed · G-0047\n")
    p = subprocess.run(["bash", "scripts/d20_caches.sh"], cwd=tmp_path, capture_output=True, text=True)
    assert p.returncode == 5


def test_manifest_check_on_fixtures(tmp_path):
    lines = []
    for d in ("runs/dets/train2", "runs/dets_light/train2"):
        (tmp_path / d).mkdir(parents=True)
        for q in SEQS:
            f = tmp_path / d / f"{q}.npz"
            f.write_bytes(f"{d}{q}".encode())
            lines.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {d}/{q}.npz")
    man = tmp_path / "README.md"

    def run():
        p = subprocess.run(["bash", "-c", f'set -euo pipefail; SEQS="{" ".join(SEQS)}"\n{_fn("manifest_check")}'
                            'manifest_check "$1" runs/dets/train2 runs/dets_light/train2', "x", str(man)],
                           cwd=tmp_path, capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr
    man.write_text("# manifest\n\n```\n" + "\n".join(lines) + "\n```\n")
    assert run() == (0, "")
    man.write_text("\n".join(lines[:-1]) + "\n")
    rc, out = run()
    assert rc == 7 and "runs/dets_light/train2/dancetrack0071.npz" in out
    man.write_text("\n".join(lines + [lines[0]]) + "\n")
    assert run()[0] == 7
    man.write_text("\n".join(lines) + "\n")
    (tmp_path / "runs/dets/train2/dancetrack0052.npz").write_bytes(b"changed")
    rc, out = run()
    assert rc == 7 and "dancetrack0052.npz sha256" in out
    (tmp_path / "runs/dets/train2/dancetrack0052.npz").unlink()
    rc, out = run()
    assert rc == 7 and "missing" in out


def test_cache_script_smoke_guard_requires_limit_and_scratch(tmp_path):
    for env in ({"LIMIT": "2"}, {"OUT_ROOT": "runs/scratch"}, {"OUT_ROOT": "runs/other"},
                {"LIMIT": "2", "OUT_ROOT": "runs"}, {"LIMIT": "2", "OUT_ROOT": "runs/other"}):
        rc, out = _cache_guard_run(tmp_path, env)
        assert rc == 5 and "FAKE" not in out, (env, rc, out)
    rc, out = _cache_guard_run(tmp_path, {"LIMIT": "2", "OUT_ROOT": "runs/scratch",
                                          "SEQS": "dancetrack0057 dancetrack0069"})
    assert rc != 5 and "sequences=2" in out and "refusing" not in out
