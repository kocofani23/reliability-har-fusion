# scripts/run_degradation_eval.py
"""Sweep degradation grid over all systems; write results/tables/degradation_eval.csv."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd

from src.data import load_har
from src.features import time_features, freq_features, quality_features
from src.degradations import (
    drop_modality, gaussian_noise, bias_shift, time_shift, saturate, conflict_swap,
)
from src.metrics import clf_metrics, ece

OUT = Path("results/tables"); OUT.mkdir(parents=True, exist_ok=True)
PRED = Path("results/predictions")


def extract_features(X_raw):
    return np.concatenate(
        [time_features(X_raw), freq_features(X_raw), quality_features(X_raw)],
        axis=1,
    ).astype(np.float32)


def build_grid(rng):
    """Each entry: (degradation, severity, apply_fn(Xa, Xg, y) -> (Xa_deg, Xg_deg))."""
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
    rng = np.random.default_rng(123)

    d = load_har()
    Xa_te_raw, Xg_te_raw = d["test"]["acc"], d["test"]["gyr"]
    yte = d["test"]["y"]

    Xa_te = np.load("data/processed/test_acc.npz")["X"]
    Xg_te = np.load("data/processed/test_gyr.npz")["X"]

    clf_a = joblib.load(PRED / "unimodal_acc.joblib")
    clf_g = joblib.load(PRED / "unimodal_gyr.joblib")
    clf_e = joblib.load(PRED / "early_fusion.joblib")
    rf    = joblib.load(PRED / "reliability_fusion.joblib")

    grid = build_grid(rng)
    rows = []

    print(f"{'degradation':20s} {'sev':10s}  acc    gyr    early  late   rel")
    for deg_name, sev, apply_fn in grid:
        Xa_raw, Xg_raw = apply_fn(Xa_te_raw, Xg_te_raw, yte)

        Xa_feat = Xa_te if np.array_equal(Xa_raw, Xa_te_raw) else extract_features(Xa_raw)
        Xg_feat = Xg_te if np.array_equal(Xg_raw, Xg_te_raw) else extract_features(Xg_raw)
        Xe_feat = np.concatenate([Xa_feat, Xg_feat], axis=1)

        # unimodal acc
        pa = clf_a.predict_proba(Xa_feat)
        m = clf_metrics(yte, pa.argmax(1)); m["ece"] = ece(pa, yte)
        rows.append(dict(system="unimodal_acc", degradation=deg_name, severity=sev, **m))

        # unimodal gyr
        pg = clf_g.predict_proba(Xg_feat)
        m = clf_metrics(yte, pg.argmax(1)); m["ece"] = ece(pg, yte)
        rows.append(dict(system="unimodal_gyr", degradation=deg_name, severity=sev, **m))

        # early fusion
        pe = clf_e.predict_proba(Xe_feat)
        m = clf_metrics(yte, pe.argmax(1)); m["ece"] = ece(pe, yte)
        rows.append(dict(system="early_fusion", degradation=deg_name, severity=sev, **m))

        # late average
        pl = 0.5 * (pa + pg)
        m = clf_metrics(yte, pl.argmax(1)); m["ece"] = ece(pl, yte)
        rows.append(dict(system="late_avg", degradation=deg_name, severity=sev, **m))

        # reliability fusion
        pf, ra, rg, conf = rf.predict_proba(Xa_raw, Xg_raw, Xa_feat, Xg_feat)
        m = clf_metrics(yte, pf.argmax(1)); m["ece"] = ece(pf, yte)
        m["mean_rel_acc"] = float(ra.mean())
        m["mean_rel_gyr"] = float(rg.mean())
        m["conflict_rate"] = float(conf.mean())
        rows.append(dict(system="reliability_fusion", degradation=deg_name, severity=sev, **m))

        print(f"{deg_name:20s} {sev:10s}  "
              f"{rows[-5]['macro_f1']:.3f}  {rows[-4]['macro_f1']:.3f}  "
              f"{rows[-3]['macro_f1']:.3f}  {rows[-2]['macro_f1']:.3f}  "
              f"{rows[-1]['macro_f1']:.3f}")

    df = pd.DataFrame(rows)
    path = OUT / "degradation_eval.csv"
    df.to_csv(path, index=False)
    print(f"\nSaved {len(df)} rows to {path}")


if __name__ == "__main__":
    main()