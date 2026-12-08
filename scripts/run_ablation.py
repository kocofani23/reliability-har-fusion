# scripts/run_ablation.py
"""Ablation of reliability-head components on the same grid as degradation_eval."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.data import load_har
from src.features import time_features, freq_features, quality_features
from src.degradations import (
    drop_modality, gaussian_noise, bias_shift, time_shift, saturate, conflict_swap,
)
from src.models import jensen_shannon
from src.metrics import clf_metrics, ece

OUT = Path("results/tables"); OUT.mkdir(parents=True, exist_ok=True)
PRED = Path("results/predictions")


def extract_features(X_raw):
    return np.concatenate(
        [time_features(X_raw), freq_features(X_raw), quality_features(X_raw)],
        axis=1,
    ).astype(np.float32)


def build_grid(rng):
    """Must match run_degradation_eval.py exactly, including seed."""
    grid = [("clean", "0", lambda Xa, Xg, y: (Xa, Xg))]
    def one(mod, name, fn, sev):
        def apply(Xa, Xg, y):
            if mod == "acc":
                return fn(Xa, y, rng), Xg
            return Xa, fn(Xg, y, rng)
        grid.append((f"{name}_{mod}", sev, apply))
    one("acc", "drop", lambda X, y, r: drop_modality(X)[0], "severe")
    one("gyr", "drop", lambda X, y, r: drop_modality(X)[0], "severe")
    for mod in ("acc", "gyr"):
        for s, sev in [(0.1, "mild"), (0.3, "moderate"), (0.6, "severe")]:
            one(mod, "noise", lambda X, y, r, s=s: gaussian_noise(X, s, r)[0], sev)
        for b, sev in [(1.0, "mild"), (3.0, "severe")]:
            one(mod, "bias", lambda X, y, r, b=b: bias_shift(X, b, r)[0], sev)
        one(mod, "shift", lambda X, y, r: time_shift(X, 20, r)[0], "moderate")
        for c, sev in [(1.0, "mild"), (0.5, "moderate"), (0.3, "severe")]:
            one(mod, "sat", lambda X, y, r, c=c: saturate(X, c)[0], sev)
        one(mod, "conflict", lambda X, y, r: conflict_swap(X, y, 0.3, r)[0], "moderate")
    grid.append(("both_drop", "severe",
                 lambda Xa, Xg, y: (np.zeros_like(Xa), np.zeros_like(Xg))))
    return grid


def main():
    rng = np.random.default_rng(123)  # MUST match run_degradation_eval.py

    d = load_har()
    Xa_te_raw = d["test"]["acc"]; Xg_te_raw = d["test"]["gyr"]
    yte = d["test"]["y"]
    Xa_te = np.load("data/processed/test_acc.npz")["X"]
    Xg_te = np.load("data/processed/test_gyr.npz")["X"]

    clf_a = joblib.load(PRED / "unimodal_acc.joblib")
    clf_g = joblib.load(PRED / "unimodal_gyr.joblib")
    rf    = joblib.load(PRED / "reliability_fusion.joblib")

    z = np.load(PRED / "augmented_set.npz")
    F_all, rel_a, rel_g = z["F"], z["rel_a"], z["rel_g"]
    print(f"augmented set: {F_all.shape}")

    # Build the two ablation heads.
    # Column layout of F (28 cols):
    #   0=conf_a  1=conf_g  2=disagree  3=js  4..15=qa(acc)  16..27=qg(gyr)
    cols_nc = [c for c in range(F_all.shape[1]) if c not in (2, 3)]   # drop conflict
    cols_nq = [0, 1, 2, 3]                                            # drop quality

    heads = {"full": (rf.rel_acc, rf.rel_gyr, None)}
    heads["no_conflict"] = (
        LogisticRegression(max_iter=1000, random_state=42).fit(F_all[:, cols_nc], rel_a),
        LogisticRegression(max_iter=1000, random_state=42).fit(F_all[:, cols_nc], rel_g),
        cols_nc,
    )
    heads["no_quality"] = (
        LogisticRegression(max_iter=1000, random_state=42).fit(F_all[:, cols_nq], rel_a),
        LogisticRegression(max_iter=1000, random_state=42).fit(F_all[:, cols_nq], rel_g),
        cols_nq,
    )

    grid = build_grid(rng)
    rows = []
    print(f"{'degradation':20s} {'sev':10s}  late   full   -conf  -qual")

    for deg_name, sev, apply_fn in grid:
        Xa_raw, Xg_raw = apply_fn(Xa_te_raw, Xg_te_raw, yte)
        Xa_feat = Xa_te if np.array_equal(Xa_raw, Xa_te_raw) else extract_features(Xa_raw)
        Xg_feat = Xg_te if np.array_equal(Xg_raw, Xg_te_raw) else extract_features(Xg_raw)

        pa = clf_a.predict_proba(Xa_feat)
        pg = clf_g.predict_proba(Xg_feat)

        # Reference: late-average
        pl = 0.5 * (pa + pg)
        m = clf_metrics(yte, pl.argmax(1)); m["ece"] = ece(pl, yte)
        rows.append(dict(system="late_avg", degradation=deg_name, severity=sev, **m))

        # Build F for this grid entry
        conf_a = pa.max(axis=1); conf_g = pg.max(axis=1)
        disagree = (pa.argmax(axis=1) != pg.argmax(axis=1)).astype(np.float64)
        js = jensen_shannon(pa, pg)
        qa = quality_features(Xa_raw)
        qg = quality_features(Xg_raw)
        F = np.column_stack([conf_a, conf_g, disagree, js, qa, qg])

        last = [pl]
        for name, (ha, hg, cols) in heads.items():
            Fc = F if cols is None else F[:, cols]
            ra = ha.predict_proba(Fc)[:, 1]
            rg = hg.predict_proba(Fc)[:, 1]
            denom = (ra + rg)[:, None] + 1e-9
            fused = (ra[:, None] * pa + rg[:, None] * pg) / denom
            m = clf_metrics(yte, fused.argmax(1)); m["ece"] = ece(fused, yte)
            rows.append(dict(system=name, degradation=deg_name, severity=sev, **m))
            last.append(fused)

        # console line: late, full, no_conflict, no_quality
        vals = [rows[-4 + k]["macro_f1"] for k in range(4)]
        print(f"{deg_name:20s} {sev:10s}  "
              f"{vals[0]:.3f}  {vals[1]:.3f}  {vals[2]:.3f}  {vals[3]:.3f}")

    df = pd.DataFrame(rows)
    path = OUT / "ablation_eval.csv"
    df.to_csv(path, index=False)
    print(f"\nSaved {len(df)} rows to {path}")


if __name__ == "__main__":
    main()