"""Budgeted trigger schedule: calls the detector when tracker confidence is
low, under a hard budget of at most one call per `budget` frames."""
import hashlib
import json
import math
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


class WindowedTrigger:
    """D4: a fixed number of detector calls per W-frame window, spent where the
    appearance signal asks for them. Stateless apart from per-window counters;
    one instance per sequence, called once per frame from frame 2 (frame 1 is
    the call made by run_sequence). Needs st.n_frames to size the last window.

    Windows cover frames 2..W+1, W+2..2W+1, ...; a window of r frames allows
    min(r, W) // budget calls (A for a full window). At frame t, with e = frames of
    the window elapsed including t, used = calls made in it, left = allowance -
    used, frames_left = frames remaining including t, since = frames_since_call
    (excluding t), call iff left > 0 and any of
      (i)   since + 1 >= min_gap, used < e // budget + B, and the appearance rule
            (no reported tracks, or fraction of confs < tau is >= phi);
      (ii)  since + 1 >= max_gap;
      (iii) frames_left <= left * min_gap and since + 1 >= max(1, frames_left // left)
            (catch-up so the allowance is spent).
    """

    def __init__(self, tau: float, phi: float, W: int = 128, A: int = 8, B: int = 2,
                 min_gap: int = 8, max_gap: int = 32, budget: int = 16):
        self.tau, self.phi, self.W, self.A, self.B = tau, phi, W, A, B
        self.min_gap, self.max_gap, self.budget = min_gap, max_gap, budget
        self.calls = 0          # excluding frame 1
        self.window_calls = 0   # calls in the current window
        self._window = -1

    def _rule(self, st: FrameState) -> bool:
        n = len(st.track_confs)
        if n == 0:
            return True
        low = sum(1 for c in st.track_confs if c < self.tau)
        return low / n >= self.phi

    def __call__(self, st: FrameState) -> bool:
        if st.n_frames < 2 or st.frame < 2 or st.frame > st.n_frames:
            raise ValueError(
                f"WindowedTrigger needs FrameState.n_frames >= frame >= 2, got "
                f"n_frames={st.n_frames}, frame={st.frame}")
        if st.frame == 2:   # first call of a sequence: reset, so an instance can be reused
            self.calls = self.window_calls = 0
            self._window = -1
        w = (st.frame - 2) // self.W
        if w != self._window:
            self._window, self.window_calls = w, 0
        start = 2 + w * self.W
        r = min(self.W, st.n_frames - 1 - w * self.W)       # frames in this window
        allowance = self.A if r >= self.W else r // self.budget
        left = allowance - self.window_calls
        if left <= 0:
            return False
        e = st.frame - start + 1
        frames_left = start + r - st.frame   # includes this frame
        gap = st.frames_since_call + 1
        fire = ((gap >= self.min_gap and self.window_calls < e // self.budget + self.B
                 and self._rule(st))
                or gap >= self.max_gap
                or (frames_left <= left * self.min_gap and gap >= max(1, frames_left // left)))
        if fire:
            self.calls += 1
            self.window_calls += 1
        return fire


D1_RULE = "frac_low_conf"
D2_RULE = "frac_low_conf_app_unc"
D3_RULE = "frac_low_conf_app"
D4_RULE = "windowed_app"
D6_RULE = "windowed_policy"
EMBED_RULES = (D2_RULE, D3_RULE)
WINDOW_BUDGETS = (12, 16)
WINDOW_KEYS = ("tau", "phi", "W", "A", "B", "min_gap", "max_gap", "budget")
ALLOWED_KEYS_D4 = {"rule", *WINDOW_KEYS, "embed_model", "embed_device"}
POLICY_WINDOW_KEYS = ("W", "A", "B", "min_gap", "max_gap", "budget")
POLICY_KEYS = (*POLICY_WINDOW_KEYS, "theta", "model_path", "model_sha256")
POLICY_OPTIONAL_KEYS = ("theta_quantile", "theta_warmup")  # D6 attempt 02+: running-quantile theta
ALLOWED_KEYS_D6 = {"rule", *POLICY_KEYS, *POLICY_OPTIONAL_KEYS, "embed_model", "embed_device"}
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
    if rule not in (D1_RULE, *EMBED_RULES, D4_RULE, D6_RULE):
        raise ValueError(f"unknown rule: {rule!r}")
    if rule == D6_RULE:
        return _parse_policy(cfg), hashlib.sha256(raw).hexdigest(), rule
    if rule == D4_RULE:
        return _parse_windowed(cfg, allow_null_tau), hashlib.sha256(raw).hexdigest(), rule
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


def _parse_windowed(cfg: dict, allow_null_tau: bool) -> dict:
    extra = set(cfg) - ALLOWED_KEYS_D4
    if extra:
        raise ValueError(f"unknown config keys: {sorted(extra)}")
    missing = [k for k in (*WINDOW_KEYS, *EMBED_KEYS) if k not in cfg]
    if missing:
        raise ValueError(f"missing config keys: {missing}")
    if cfg["tau"] is None and not allow_null_tau:
        raise ValueError("tau is null/missing (calibration not done)")
    if cfg["budget"] not in WINDOW_BUDGETS or type(cfg["budget"]) is not int:
        raise ValueError(f"budget must be one of {WINDOW_BUDGETS}, got {cfg['budget']!r}")
    for k in ("W", "A", "B", "min_gap", "max_gap"):
        if type(cfg[k]) is not int or cfg[k] < 0:
            raise ValueError(f"{k} must be a non-negative integer, got {cfg[k]!r}")
    b = cfg["budget"]
    if cfg["W"] < 1 or cfg["W"] % b != 0 or cfg["A"] * b != cfg["W"]:
        raise ValueError(f"W must be a multiple of budget {b} with A = W / {b} "
                         f"(W={cfg['W']!r}, A={cfg['A']!r})")
    if cfg["min_gap"] < 1 or cfg["max_gap"] < cfg["min_gap"]:
        raise ValueError(f"need 1 <= min_gap <= max_gap, got min_gap={cfg['min_gap']!r}, "
                         f"max_gap={cfg['max_gap']!r}")
    if cfg["embed_model"] not in EMBED_MODELS:
        raise ValueError(f"embed_model must be one of {EMBED_MODELS}, got {cfg['embed_model']!r}")
    if cfg["embed_device"] not in EMBED_DEVICES:
        raise ValueError(f"embed_device must be one of {EMBED_DEVICES}, got {cfg['embed_device']!r}")
    return {k: cfg[k] for k in (*WINDOW_KEYS, *EMBED_KEYS)}


def _parse_policy(cfg: dict) -> dict:
    """D6 windowed_policy: budget 12 only, A = W // 12, model file sha256 checked here
    (before any job runs); the model itself is loaded in the worker."""
    extra = set(cfg) - ALLOWED_KEYS_D6
    if extra:
        raise ValueError(f"unknown config keys: {sorted(extra)}")
    missing = [k for k in (*POLICY_KEYS, *EMBED_KEYS) if k not in cfg]
    if missing:
        raise ValueError(f"missing config keys: {missing}")
    if cfg["budget"] != 12 or type(cfg["budget"]) is not int:
        raise ValueError(f"budget must be 12, got {cfg['budget']!r}")
    for k in ("W", "A", "B", "min_gap", "max_gap"):
        if type(cfg[k]) is not int or cfg[k] < 0:
            raise ValueError(f"{k} must be a non-negative integer, got {cfg[k]!r}")
    if cfg["W"] < 1 or cfg["W"] % 12 != 0 or cfg["A"] != cfg["W"] // 12:
        raise ValueError(f"W must be a multiple of 12 with A = W // 12 "
                         f"(W={cfg['W']!r}, A={cfg['A']!r})")
    if cfg["min_gap"] < 1 or cfg["max_gap"] < cfg["min_gap"]:
        raise ValueError(f"need 1 <= min_gap <= max_gap, got min_gap={cfg['min_gap']!r}, "
                         f"max_gap={cfg['max_gap']!r}")
    th = cfg["theta"]
    if type(th) not in (int, float) or not math.isfinite(th):
        raise ValueError(f"theta must be a finite number, got {th!r}")
    if cfg["embed_model"] not in EMBED_MODELS:
        raise ValueError(f"embed_model must be one of {EMBED_MODELS}, got {cfg['embed_model']!r}")
    if cfg["embed_device"] not in EMBED_DEVICES:
        raise ValueError(f"embed_device must be one of {EMBED_DEVICES}, got {cfg['embed_device']!r}")
    opt = [k for k in POLICY_OPTIONAL_KEYS if k in cfg]
    if opt and len(opt) != len(POLICY_OPTIONAL_KEYS):
        raise ValueError(f"theta_quantile and theta_warmup go together, got only {opt}")
    if opt:
        q, w = cfg["theta_quantile"], cfg["theta_warmup"]
        if type(q) is not float or not 0.0 < q < 1.0:
            raise ValueError(f"theta_quantile must be a float in (0, 1), got {q!r}")
        if type(w) is not int or w < 1:
            raise ValueError(f"theta_warmup must be an integer >= 1, got {w!r}")
    from sdb.policy import check_model_sha
    check_model_sha(cfg["model_path"], cfg["model_sha256"])
    return {k: cfg[k] for k in (*POLICY_KEYS, *opt, *EMBED_KEYS)}


def split_trigger_params(params: dict) -> tuple[dict, dict | None]:
    """(trigger kwargs, embedder settings or None for the D1 rule). Kwargs are
    WindowedTrigger's for the D4 rule (recognised by the key W), else BudgetedTrigger's."""
    keys = POLICY_KEYS if "theta" in params else WINDOW_KEYS if "W" in params else TRIGGER_KEYS
    kw = {k: params[k] for k in keys}
    if keys is POLICY_KEYS:
        kw.update({k: params[k] for k in POLICY_OPTIONAL_KEYS if k in params})
    emb = {k: params[k] for k in EMBED_KEYS} if EMBED_KEYS[0] in params else None
    return kw, emb


def load_trigger(path: Path):
    params = parse_trigger_config(path)[0]
    if "theta" in params:
        from sdb.policy import PolicyTrigger
        return PolicyTrigger.from_params(split_trigger_params(params)[0])
    if "W" in params:
        return WindowedTrigger(**split_trigger_params(params)[0])
    return BudgetedTrigger(**split_trigger_params(params)[0])


def config_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
