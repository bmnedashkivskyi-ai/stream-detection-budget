"""Budgeted trigger schedule: calls the detector when tracker confidence is
low, under a hard budget of at most one call per `budget` frames."""
import hashlib
import json
from pathlib import Path

from sdb.track import FrameState


class BudgetedTrigger:
    """Stateful; one instance per sequence. Called once per frame from frame 2."""

    def __init__(self, tau: float, phi: float, c_max: float, budget: int = 16,
                 min_gap: int = 0):
        # min_gap (D1 attempt 3): rule (i) may fire only when the gap since the
        # last call, frames_since_call + 1, is >= min_gap. Full credit is not
        # affected. 0 keeps the attempt 1-2 behaviour.
        self.tau, self.phi, self.c_max, self.budget = tau, phi, c_max, budget
        self.min_gap = min_gap
        self.credit = 0.0
        self.calls = 0  # excluding frame 1

    def _rule(self, st: FrameState) -> bool:
        n = len(st.track_confs)
        if n == 0:
            return True
        low = sum(1 for c in st.track_confs if c < self.tau)
        return low / n >= self.phi

    def __call__(self, st: FrameState) -> bool:
        self.credit += 1.0 / self.budget
        rule_ok = st.frames_since_call + 1 >= self.min_gap and self._rule(st)
        if self.credit >= 1 and (rule_ok or self.credit >= self.c_max):
            self.credit -= 1
            self.calls += 1
            return True
        return False


ALLOWED_KEYS = {"rule", "tau", "phi", "c_max", "budget", "min_gap"}


def parse_trigger_config(path: Path) -> tuple[dict, str]:
    """Read the file once; return (BudgetedTrigger kwargs, sha256 of those bytes)."""
    raw = Path(path).read_bytes()
    cfg = json.loads(raw)
    if cfg.get("rule") != "frac_low_conf":
        raise ValueError(f"unknown rule: {cfg.get('rule')!r}")
    extra = set(cfg) - ALLOWED_KEYS
    if extra:
        raise ValueError(f"unknown config keys: {sorted(extra)}")
    if cfg.get("tau") is None:
        raise ValueError("tau is null/missing (calibration not done)")
    if cfg.get("budget") != 16:
        raise ValueError(f"budget must be 16, got {cfg.get('budget')!r}")
    for k in ("phi", "c_max"):
        if k not in cfg:
            raise ValueError(f"{k} missing")
    params = {"tau": cfg["tau"], "phi": cfg["phi"], "c_max": cfg["c_max"], "budget": 16,
              "min_gap": int(cfg.get("min_gap", 0))}
    return params, hashlib.sha256(raw).hexdigest()


def load_trigger(path: Path) -> BudgetedTrigger:
    return BudgetedTrigger(**parse_trigger_config(path)[0])


def config_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
