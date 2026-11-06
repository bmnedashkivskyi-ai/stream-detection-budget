"""Train the D6 call-policy model and apply the pre-registered stop check.

Model: HistGradientBoostingRegressor(squared_error, max_iter=200, lr 0.1,
max_leaf_nodes 15, random_state 0) on rows.npz (sdb.policy_log) -> label e_t.
Stop check: GroupKFold(5) by sequence; Spearman of out-of-fold predictions vs y
against Spearman of feature 1 (X[:, 0]) vs y on the same rows; stop if
model < feature1 + 0.05. theta = median of the final model's (fitted on all
rows) predictions over the training rows with stride == 12 and gap == --theta-gap (default 12).
Everything goes to the --report json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

TRAIN_SEQS = frozenset(f"dancetrack{i:04d}" for i in (
    1, 2, 15, 16, 20, 23, 24, 27, 29, 33, 37, 39, 44, 45, 49))
MARGIN = 0.05
FOLDS = 5


def sibling_report_path(model_path: Path) -> Path:
    return model_path.with_name(model_path.name + ".report.json")


def make_model():
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(loss="squared_error", max_iter=200, learning_rate=0.1,
                                         max_leaf_nodes=15, random_state=0,
                                         early_stopping=False)


def _rho(a, b) -> float:
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


def train(X, y, seq, stride, gap, cv: bool = True, folds: int = FOLDS, theta_gap: int = 12,
          theta_all: bool = False):
    """Returns (fitted model, report dict)."""
    X, y, seq = np.asarray(X, np.float64), np.asarray(y, np.float64), np.asarray(seq)
    bad = sorted(set(seq.tolist()) - TRAIN_SEQS)
    if bad:
        raise ValueError(f"not training sequences (dev/val are never read by training): {bad}")
    n_seq = len(set(seq.tolist()))
    rep = {"model_params": {"loss": "squared_error", "max_iter": 200, "learning_rate": 0.1,
                           "max_leaf_nodes": 15, "random_state": 0, "early_stopping": False},
           "n_rows": int(len(y)), "n_sequences": n_seq, "sequences": sorted(set(seq.tolist())),
           "cv_folds": folds, "margin": MARGIN, "cv_skipped": not cv}
    if cv:
        if n_seq < folds:
            raise ValueError(f"grouped CV needs at least {folds} sequences, got {n_seq}")
        from sklearn.model_selection import GroupKFold
        oof = np.zeros(len(y))
        for tr, te in GroupKFold(folds).split(X, y, seq):
            oof[te] = make_model().fit(X[tr], y[tr]).predict(X[te])
        rep["cv_spearman_model"] = _rho(oof, y)
        rep["cv_spearman_feature1"] = _rho(X[:, 0], y)
        rep["stop"] = bool(rep["cv_spearman_model"] < rep["cv_spearman_feature1"] + MARGIN)
    model = make_model().fit(X, y)
    if theta_all:   # D7: theta over every row
        sel = np.ones(len(y), bool)
        rep["theta_gap"] = None
        rep["theta_basis"] = ("median of the final model's (fitted on all rows) predictions over "
                              f"all rows ({int(sel.sum())})")
    else:
        sel = (np.asarray(stride) == 12) & (np.asarray(gap) == theta_gap)
        if not sel.any():
            raise ValueError(
                f"no training rows with stride 12 and gap {theta_gap} for theta")
        rep["theta_gap"] = theta_gap
        rep["theta_basis"] = ("median of predicted e_t by the final model (fitted on all rows) over "
                              f"the {int(sel.sum())} training rows with stride == 12 and gap == {theta_gap}")
    rep["theta"] = float(np.median(model.predict(X[sel])))
    rep["n_theta_rows"] = int(sel.sum())
    return model, rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path, nargs="+", required=True,
                    help="one or more rows.npz (sdb.policy_log), concatenated in this order")
    ap.add_argument("--out-model", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--no-cv", action="store_true", help="smoke only: skip grouped CV and the stop check")
    ap.add_argument("--theta-gap", type=int, default=12,
                    help="gap of the stride-12 rows used for theta (spec: 12)")
    ap.add_argument("--theta-all", action="store_true",
                    help="D7: theta = median of the final model's predictions over all rows")
    a = ap.parse_args(argv)
    import joblib
    import sklearn
    zs = [np.load(r) for r in a.rows]
    cat = {k: np.concatenate([z[k] for z in zs]) for k in ("X", "y", "seq", "stride", "gap")}
    model, rep = train(cat["X"], cat["y"], cat["seq"], cat["stride"], cat["gap"], cv=not a.no_cv,
                       theta_gap=a.theta_gap, theta_all=a.theta_all)
    a.out_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, a.out_model)
    rep["model_path"] = str(a.out_model)
    rep["model_sha256"] = hashlib.sha256(a.out_model.read_bytes()).hexdigest()
    shas = [hashlib.sha256(r.read_bytes()).hexdigest() for r in a.rows]
    rep["rows_sha256"] = shas[0] if len(shas) == 1 else shas
    rep["sklearn_version"], rep["joblib_version"] = sklearn.__version__, joblib.__version__
    a.report.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(rep, indent=2) + "\n"
    a.report.write_text(text)
    sibling_report_path(a.out_model).write_text(text)   # read by scripts/d6_attempt.sh
    if not a.no_cv:
        print(f"cv_spearman_model {rep['cv_spearman_model']!r}")
        print(f"cv_spearman_feature1 {rep['cv_spearman_feature1']!r}")
        print(f"stop {rep['stop']}")
    print(f"theta {rep['theta']!r}")
    print(f"model_sha256 {rep['model_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
