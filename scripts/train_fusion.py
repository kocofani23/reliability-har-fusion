import sys
import json
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from src.data import load_har
from src.features import time_features, freq_features, quality_features
from src.degradations import (
    drop_modality, gaussian_noise, bias_shift, time_shift, saturate, conflict_swap,
)
from src.models import ReliabilityFusion, jensen_shannon
from src.metrics import clf_metrics, ece
from src.resources import measure_system

OUT = Path("results/predictions")
OUT.mkdir(parents=True, exist_ok=True)


def extract_features(X_raw):
    """Full 51-dim feature vector from (N, 128, 3) raw."""
    return np.concatenate(
        [time_features(X_raw), freq_features(X_raw), quality_features(X_raw)],
        axis=1,
    ).astype(np.float32)


def make_unimodal():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def main():
    rng = np.random.default_rng(42)

    # --------------------------------------------------------------- load data
    print("Loading raw + cached features ...")
    d = load_har()
    Xa_tr_raw, Xg_tr_raw = d["train"]["acc"], d["train"]["gyr"]
    Xa_te_raw, Xg_te_raw = d["test"]["acc"],  d["test"]["gyr"]
    ytr = d["train"]["y"]
    yte = d["test"]["y"]

    Xa_tr = np.load("data/processed/train_acc.npz")["X"]
    Xg_tr = np.load("data/processed/train_gyr.npz")["X"]
    Xa_te = np.load("data/processed/test_acc.npz")["X"]
    Xg_te = np.load("data/processed/test_gyr.npz")["X"]
    print(f"  train acc={Xa_tr.shape} gyr={Xg_tr.shape} y={ytr.shape}")
    print(f"  test  acc={Xa_te.shape} gyr={Xg_te.shape} y={yte.shape}")

    # ------------------------------------------------- train clean baselines
    print("\nTraining unimodal + early fusion on clean data ...")
    clf_a = make_unimodal().fit(Xa_tr, ytr)
    clf_g = make_unimodal().fit(Xg_tr, ytr)
    joblib.dump(clf_a, OUT / "unimodal_acc.joblib")
    joblib.dump(clf_g, OUT / "unimodal_gyr.joblib")

    Xe_tr = np.concatenate([Xa_tr, Xg_tr], axis=1)
    Xe_te = np.concatenate([Xa_te, Xg_te], axis=1)
    clf_e = make_unimodal().fit(Xe_tr, ytr)
    joblib.dump(clf_e, OUT / "early_fusion.joblib")

    print("Clean test (sanity check):")
    for name, clf, X in (("acc", clf_a, Xa_te),
                         ("gyr", clf_g, Xg_te),
                         ("early", clf_e, Xe_te)):
        p = clf.predict_proba(X)
        m = clf_metrics(yte, p.argmax(1)); m["ece"] = ece(p, yte)
        print(f"  {name:6s} macro_f1={m['macro_f1']:.4f} acc={m['acc']:.4f} ece={m['ece']:.4f}")

    # ------------------------------------------ build augmented training set
    print("\nBuilding augmented training set ...")

    def one_side(fn):
        """Apply fn to a single modality; other stays clean."""
        def apply(Xa, Xg):
            Xa_d, _ = fn(Xa)
            return Xa_d, Xg
        return apply

    def other_side(fn):
        def apply(Xa, Xg):
            Xg_d, _ = fn(Xg)
            return Xa, Xg_d
        return apply

    variants = [("clean", lambda a, g: (a, g))]
    for mod, wrap in (("acc", one_side), ("gyr", other_side)):
        variants.append((f"drop_{mod}", wrap(drop_modality)))
        for s in (0.1, 0.3, 0.6):
            variants.append((f"noise_{mod}_{s}", wrap(lambda X, s=s: gaussian_noise(X, s, rng))))
        for b in (1.0, 3.0):
            variants.append((f"bias_{mod}_{b}", wrap(lambda X, b=b: bias_shift(X, b, rng))))
        variants.append((f"shift_{mod}", wrap(lambda X: time_shift(X, 20, rng))))
        for c, sev in [(1.0, "mild"), (0.5, "moderate"), (0.3, "severe")]:
            variants.append((f"sat_{mod}_{c}", wrap(lambda X, c=c: saturate(X, c))))
        variants.append((f"conflict_{mod}", wrap(lambda X: conflict_swap(X, ytr, 0.3, rng))))
    variants.append(("both_drop", lambda a, g: (np.zeros_like(a), np.zeros_like(g))))

    print(f"  {len(variants)} variants")

    F_rows, y_rel_a, y_rel_g = [], [], []
    for name, apply_fn in variants:
        t0 = time.time()
        Xa_v_raw, Xg_v_raw = apply_fn(Xa_tr_raw, Xg_tr_raw)

        # Reuse cache when a modality was not modified.
        Xa_v_feat = Xa_tr if np.array_equal(Xa_v_raw, Xa_tr_raw) else extract_features(Xa_v_raw)
        Xg_v_feat = Xg_tr if np.array_equal(Xg_v_raw, Xg_tr_raw) else extract_features(Xg_v_raw)

        pa = clf_a.predict_proba(Xa_v_feat)
        pg = clf_g.predict_proba(Xg_v_feat)
        conf_a = pa.max(axis=1); conf_g = pg.max(axis=1)
        disagree = (pa.argmax(axis=1) != pg.argmax(axis=1)).astype(np.float64)
        js = jensen_shannon(pa, pg)
        qa = quality_features(Xa_v_raw)
        qg = quality_features(Xg_v_raw)

        F_rows.append(np.column_stack([conf_a, conf_g, disagree, js, qa, qg]))
        y_rel_a.append((pa.argmax(axis=1) == ytr).astype(int))
        y_rel_g.append((pg.argmax(axis=1) == ytr).astype(int))
        print(f"    {name:24s} {time.time() - t0:5.2f}s")

    F_all    = np.vstack(F_rows)
    y_rel_a  = np.concatenate(y_rel_a)
    y_rel_g  = np.concatenate(y_rel_g)
    np.savez_compressed(OUT / "augmented_set.npz",
                        F=F_all, rel_a=y_rel_a, rel_g=y_rel_g)
    print(f"  head training set: {F_all.shape}  "
          f"pos-rate acc={y_rel_a.mean():.3f} gyr={y_rel_g.mean():.3f}")

    # -------------------------------------------------- fit reliability head
    print("\nFitting reliability heads ...")
    rf = ReliabilityFusion(clf_a, clf_g)
    rf.rel_acc = LogisticRegression(max_iter=1000, random_state=42).fit(F_all, y_rel_a)
    rf.rel_gyr = LogisticRegression(max_iter=1000, random_state=42).fit(F_all, y_rel_g)

    # -------------------------------------------------- clean-test evaluation
    fused, ra, rg, conf = rf.predict_proba(Xa_te_raw, Xg_te_raw, Xa_te, Xg_te)
    m_fus = clf_metrics(yte, fused.argmax(1)); m_fus["ece"] = ece(fused, yte)

    late_probs = 0.5 * (clf_a.predict_proba(Xa_te) + clf_g.predict_proba(Xg_te))
    m_late = clf_metrics(yte, late_probs.argmax(1))

    print("\nClean test:")
    print(f"  late-avg  macro_f1={m_late['macro_f1']:.4f}")
    print(f"  fusion    macro_f1={m_fus['macro_f1']:.4f}  ece={m_fus['ece']:.4f}")
    print(f"  mean reliability acc={ra.mean():.3f} gyr={rg.mean():.3f}  "
          f"conflict_rate={conf.mean():.3f}")

    if abs(m_fus["macro_f1"] - m_late["macro_f1"]) > 0.03:
        print("  WARN: fusion differs from late-average by >3pt on clean data")

    np.savez(OUT / "fusion_clean.npz",
             fused=fused, late=late_probs, rel_acc=ra, rel_gyr=rg,
             conflict=conf, y=yte)
    joblib.dump(rf, OUT / "reliability_fusion.joblib")

    with open(OUT / "fusion_metrics.json", "w") as f:
        json.dump({"fusion": m_fus, "late_avg": m_late}, f, indent=2)

    # ------------------------------------------------------ resource metrics
    print("\nResource measurements ...")
    resources = {}

    resources["reliability_fusion"] = measure_system(
        "reliability_fusion",
        lambda: rf.predict_proba(Xa_te_raw, Xg_te_raw, Xa_te, Xg_te),
        (), n_windows=len(yte),
        model_path=str(OUT / "reliability_fusion.joblib"),
    )
    for name, clf, X in (("unimodal_acc", clf_a, Xa_te),
                         ("unimodal_gyr", clf_g, Xg_te),
                         ("early_fusion", clf_e, Xe_te)):
        resources[name] = measure_system(
            name,
            (lambda clf=clf, X=X: clf.predict_proba(X)),
            (), n_windows=len(yte),
            model_path=str(OUT / f"{name}.joblib"),
        )

    for k, v in resources.items():
        print(f"  {k:22s} {v['mean_ms_per_window']*1000:7.3f} us/window  "
              f"{v.get('model_size_mb', 0):.2f} MB")

    with open(OUT / "resources_all.json", "w") as f:
        json.dump(resources, f, indent=2)

    print("\nSaved to", OUT)


if __name__ == "__main__":
    main()