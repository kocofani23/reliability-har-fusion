import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from src.metrics import clf_metrics, ece

def load(split):
    za = np.load(f"data/processed/{split}_acc.npz")
    zg = np.load(f"data/processed/{split}_gyr.npz")
    return za["X"], zg["X"], za["y"], zg["subject"]

def run_early(Xa_tr, Xg_tr, ytr, Xa_te, Xg_te, yte):
    Xtr = np.concatenate([Xa_tr, Xg_tr], axis=1)
    Xte = np.concatenate([Xa_te, Xg_te], axis=1)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    clf.fit(Xtr, ytr)
    probs = clf.predict_proba(Xte)
    return probs

def run_late_avg(pa_te, pg_te):
    return (pa_te + pg_te) / 2.0

def main():
    Xa_tr, Xg_tr, ytr, _ = load("train")
    Xa_te, Xg_te, yte, _ = load("test")

    # late-average needs unimodal probs; retrain quickly to be self-contained
    def unimodal(Xtr, Xte):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        clf.fit(Xtr, ytr)
        return clf.predict_proba(Xte)

    pa = unimodal(Xa_tr, Xa_te)
    pg = unimodal(Xg_tr, Xg_te)

    results = {
        "early_fusion": clf_metrics(yte, run_early(Xa_tr, Xg_tr, ytr, Xa_te, Xg_te, yte).argmax(1)),
        "late_avg":     clf_metrics(yte, run_late_avg(pa, pg).argmax(1)),
    }
    for k, v in results.items():
        print(k, v)

    out = Path("results/predictions"); out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "baselines.npz",
             early=run_early(Xa_tr, Xg_tr, ytr, Xa_te, Xg_te, yte),
             late=(pa + pg) / 2.0, y=yte)
    with open(out / "baselines_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()