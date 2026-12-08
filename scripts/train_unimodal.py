import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from src.metrics import clf_metrics, ece

def load(split, mod):
    z = np.load(f"data/processed/{split}_{mod}.npz")
    return z["X"], z["y"]

def main(mod):
    Xtr, ytr = load("train", mod)
    Xte, yte = load("test", mod)

    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    clf.fit(Xtr, ytr)

    probs = clf.predict_proba(Xte)
    m = clf_metrics(yte, probs.argmax(1))
    m["ece"] = ece(probs, yte)
    print(mod, m)

    out = Path("results/predictions"); out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"unimodal_{mod}.npz", probs=probs, y=yte)

    with open(out / f"unimodal_{mod}_metrics.json", "w") as f:
        json.dump(m, f, indent=2)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", choices=["acc", "gyr"], required=True)
    main(ap.parse_args().modality)