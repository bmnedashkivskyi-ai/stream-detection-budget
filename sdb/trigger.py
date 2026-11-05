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


D1_RULE = "frac_low_conf"
D2_RULE = "frac_low_conf_app_unc"
D3_RULE = "frac_low_conf_app"
EMBED_RULES = (D2_RULE, D3_RULE)
TRIGGER_KEYS = ("tau", "phi", "c_max", "budget", "min_gap")
EMBED_KEYS = ("embed_model", "embed_device")
EMBED_MODELS = ("resnet18_imagenet1k_v1",)
EMBED_DEVICES = ("cuda", "cpu")
ALLOWED_KEYS = {"rule", *TRIGGER_KEYS}
ALLOWED_KEYS_D2 = ALLOWED_KEYS | set(EMBED_KEYS)


def parse_trigger_config(path: Path, allow_null_tau: bool = False) -> tuple[dict, str]:
    """Read the file once; return (params, sha256 of those bytes).
    See parse_trigger_config_rule for the variant that also returns the rule.
    """
    params, sha, _ = parse_trigger_config_rule(path, allow_null_tau)
    return params, sha


def parse_trigger_config_rule(path: Path, allow_null_tau: bool = False
                              ) -> tuple[dict, str, str]:
    """As parse_trigger_config, plus the rule name: (params, sha256, rule).

    D1 rule: params are BudgetedTrigger kwargs. D2 and D3 rules additionally holds
    embed_model and embed_device; use split_trigger_params to separate them.

    allow_null_tau is for the calibration read path only (tau is what is being
    calibrated); runs never pass it."""
    raw = Path(path).read_bytes()
    cfg = json.loads(raw)
    rule = cfg.get("rule")
    if rule not in (D1_RULE, *EMBED_RULES):
        raise ValueError(f"unknown rule: {rule!r}")
    extra = set(cfg) - (ALLOWED_KEYS_D2 if rule in EMBED_RULES else ALLOWED_KEYS)
    if extra:
        raise ValueError(f"unknown config keys: {sorted(extra)}")
    if cfg.get("tau") is None and not allow_null_tau:
        raise ValueError("tau is null/missing (calibration not done)")
    if cfg.get("budget") != 16:
        raise ValueError(f"budget must be 16, got {cfg.get('budget')!r}")
    for k in ("phi", "c_max"):
        if k not in cfg:
            raise ValueError(f"{k} missing")
    params = {"tau": cfg["tau"], "phi": cfg["phi"], "c_max": cfg["c_max"], "budget": 16,
              "min_gap": int(cfg.get("min_gap", 0))}
    if rule in EMBED_RULES:
        if cfg.get("embed_model") not in EMBED_MODELS:
            raise ValueError(f"embed_model must be one of {EMBED_MODELS}, "
                             f"got {cfg.get('embed_model')!r}")
        if cfg.get("embed_device") not in EMBED_DEVICES:
            raise ValueError(f"embed_device must be one of {EMBED_DEVICES}, "
                             f"got {cfg.get('embed_device')!r}")
        params["embed_model"] = cfg["embed_model"]
        params["embed_device"] = cfg["embed_device"]
    return params, hashlib.sha256(raw).hexdigest(), rule


def split_trigger_params(params: dict) -> tuple[dict, dict | None]:
    """(BudgetedTrigger kwargs, embedder settings or None for the D1 rule)."""
    kw = {k: params[k] for k in TRIGGER_KEYS}
    emb = {k: params[k] for k in EMBED_KEYS} if EMBED_KEYS[0] in params else None
    return kw, emb


def load_trigger(path: Path) -> BudgetedTrigger:
    return BudgetedTrigger(**split_trigger_params(parse_trigger_config(path)[0])[0])


def config_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
