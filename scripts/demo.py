# scripts/demo.py
"""Live demonstration of the reliability-aware multimodal fusion system.

Runs five cases on saved models — clean, missing (acc / gyr), noisy (gyr),
and conflicting (acc) — and prints a compact card per window showing
ground truth, per-modality predictions, reliability scores, conflict flag,
late-average prediction, and fusion prediction.

For a recorded submission, use:
    python scripts/demo.py --best

For the fuller 6-window-per-case version:
    python scripts/demo.py

For one case only:
    python scripts/demo.py --case drop_gyr
"""
import sys
import argparse
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np

from src.data import load_har, ACTIVITIES
from src.features import time_features, freq_features, quality_features
from src.degradations import drop_modality


PRED = Path("results/predictions")
TABLES = Path("results/tables")
DEMO_DIR = Path("demo")
DEMO_DIR.mkdir(exist_ok=True)

SAMPLE_IDX = [10, 200, 500, 1500, 2500, 2900]
WINDOW_SEED = 999

ACTIVITY_NAMES = [ACTIVITIES[k] for k in sorted(ACTIVITIES.keys())]


def extract_features(X_raw):
    return np.concatenate(
        [time_features(X_raw), freq_features(X_raw), quality_features(X_raw)],
        axis=1,
    ).astype(np.float32)


def load_context():
    """Per-case (late_f1, rel_f1) from the eval CSV, for context lines."""
    p = TABLES / "degradation_eval.csv"
    if not p.exists():
        return {}
    import pandas as pd
    df = pd.read_csv(p)
    cases = {
        "clean":        ("clean", "0"),
        "drop_acc":     ("drop_acc", "severe"),
        "drop_gyr":     ("drop_gyr", "severe"),
        "noise_gyr":    ("noise_gyr", "severe"),
        "conflict_acc": ("conflict_acc", "moderate"),
    }
    ctx = {}
    for name, (deg, sev) in cases.items():
        m = df[(df.degradation == deg) & (df.severity == sev)]
        if m.empty:
            continue
        late = m[m.system == "late_avg"].macro_f1
        rel  = m[m.system == "reliability_fusion"].macro_f1
        if not late.empty and not rel.empty:
            ctx[name] = (float(late.iloc[0]), float(rel.iloc[0]))
    return ctx


def case_batch(name, Xa_full, Xg_full, y_full, idx):
    """Return (Xa, Xg, y) for the given global test indices under case `name`.

    Per-window degradation uses WINDOW_SEED + window_index, so pick-best
    and single-window runs give identical results.
    """
    Xa = Xa_full[idx].copy()
    Xg = Xg_full[idx].copy()
    y  = y_full[idx].copy()

    if name == "clean":
        pass
    elif name == "drop_acc":
        Xa, _ = drop_modality(Xa)
    elif name == "drop_gyr":
        Xg, _ = drop_modality(Xg)
    elif name == "noise_gyr":
        for k in range(len(idx)):
            r = np.random.default_rng(WINDOW_SEED + int(idx[k]))
            Xg[k] = Xg[k] + r.normal(0, 0.6, Xg[k].shape).astype(Xg[k].dtype)
    elif name == "conflict_acc":
        for k, orig_y in enumerate(y):
            r = np.random.default_rng(WINDOW_SEED + int(idx[k]))
            wrong = np.where(y_full != orig_y)[0]
            j = int(r.choice(wrong))
            Xa[k] = Xa_full[j]
    else:
        raise ValueError(name)
    return Xa, Xg, y


def describe_case(name):
    return {
        "clean":        "both modalities intact",
        "drop_acc":     "accelerometer zeroed (missing modality)",
        "drop_gyr":     "gyroscope zeroed (missing modality)",
        "noise_gyr":    "gyroscope + Gaussian noise (sigma=0.6)",
        "conflict_acc": "accelerometer replaced with a different activity "
                        "(clean but wrong; every window swapped in this demo)",
    }[name]


def diagnose(raw):
    rng = raw.max(axis=0) - raw.min(axis=0)
    if rng.max() < 1e-6:
        return "flat (all identical)"
    if raw.std(axis=0).max() < 0.01:
        return "near-constant"
    if rng.max() > 40:
        return "extreme amplitude"
    return "looks nominal"


def mark(cond):
    return "✓" if cond else "✗"


def run_case(name, rf, clf_a, clf_g, d, idx, ctx):
    Xa_full, Xg_full = d["test"]["acc"], d["test"]["gyr"]
    y_full = d["test"]["y"]

    Xa, Xg, y = case_batch(name, Xa_full, Xg_full, y_full, idx)
    Xa_feat = extract_features(Xa)
    Xg_feat = extract_features(Xg)

    pa = clf_a.predict_proba(Xa_feat)
    pg = clf_g.predict_proba(Xg_feat)
    p_late = 0.5 * (pa + pg)
    p_fused, ra, rg, conf = rf.predict_proba(Xa, Xg, Xa_feat, Xg_feat)

    print("═" * 78)
    print(f"CASE: {name}")
    print(f"  {describe_case(name)}")
    if name in ctx:
        late_f1, rel_f1 = ctx[name]
        winner = "reliability wins" if rel_f1 > late_f1 else "late-avg wins"
        print(f"  Full test set, same degradation:")
        print(f"    late-avg macro-F1 = {late_f1:.3f}   "
              f"reliability = {rel_f1:.3f}   → {winner}")
    print("═" * 78)
    print()

    for i in range(len(idx)):
        y_true = int(y[i])
        pa_cls = int(pa[i].argmax()); pg_cls = int(pg[i].argmax())
        pl_cls = int(p_late[i].argmax()); pr_cls = int(p_fused[i].argmax())
        acc_range = Xa[i].max(0) - Xa[i].min(0)
        gyr_range = Xg[i].max(0) - Xg[i].min(0)
        conf_str = "YES" if int(conf[i]) else "no"

        print(f"Window {i}  (test index {int(idx[i])})")
        print(f"  Ground truth : {ACTIVITY_NAMES[y_true]}")
        print(f"  Raw ranges   : acc={acc_range.round(2).tolist()}  "
              f"gyr={gyr_range.round(2).tolist()}")
        print(f"  Diagnosis    : acc: {diagnose(Xa[i])} | gyr: {diagnose(Xg[i])}")
        print(f"  Unimodal acc : {ACTIVITY_NAMES[pa_cls]:<20s} "
              f"p={pa[i, pa_cls]:.2f}  trust={float(ra[i]):.2f}")
        print(f"  Unimodal gyr : {ACTIVITY_NAMES[pg_cls]:<20s} "
              f"p={pg[i, pg_cls]:.2f}  trust={float(rg[i]):.2f}")
        print(f"  Conflict     : {conf_str}")
        print(f"  Late-average : {ACTIVITY_NAMES[pl_cls]:<20s} "
              f"p={p_late[i, pl_cls]:.2f}  [{mark(pl_cls == y_true)}]")
        print(f"  Reliability  : {ACTIVITY_NAMES[pr_cls]:<20s} "
              f"p={p_fused[i, pr_cls]:.2f}  [{mark(pr_cls == y_true)}]")
        print()

    n = len(idx)
    late_correct = int((p_late.argmax(1) == y).sum())
    rel_correct  = int((p_fused.argmax(1) == y).sum())
    print(f"Summary: late-avg {late_correct}/{n} correct   "
          f"reliability {rel_correct}/{n} correct")
    print(f"         mean trust acc={float(ra.mean()):.2f} "
          f"gyr={float(rg.mean()):.2f}   "
          f"conflict rate={float(conf.mean()):.2f}")
    print()
    print()


def pick_best(name, rf, clf_a, clf_g, d):
    """Pick the single global test index that best illustrates the case."""
    Xa_full, Xg_full = d["test"]["acc"], d["test"]["gyr"]
    y_full = d["test"]["y"]
    idx = np.arange(len(y_full))
    Xa, Xg, y = case_batch(name, Xa_full, Xg_full, y_full, idx)
    Xa_feat = extract_features(Xa)
    Xg_feat = extract_features(Xg)

    pa = clf_a.predict_proba(Xa_feat)
    pg = clf_g.predict_proba(Xg_feat)
    p_late = 0.5 * (pa + pg)
    p_fused, ra, rg, _conf = rf.predict_proba(Xa, Xg, Xa_feat, Xg_feat)

    late_ok = p_late.argmax(1) == y
    rel_ok  = p_fused.argmax(1) == y

    if name == "conflict_acc":
        mask = late_ok & ~rel_ok             # honest failure
        score = np.where(mask, p_late.max(1), -1)
    elif name == "clean":
        mask = late_ok & rel_ok               # both correct
        score = np.where(mask, ra + rg, -1)
    else:
        mask = rel_ok & ~late_ok              # fusion win
        score = np.where(mask, p_fused.max(1), -1)

    if (score < 0).all():
        score = ra + rg
    return int(score.argmax())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="all",
                    choices=["clean", "drop_acc", "drop_gyr", "noise_gyr",
                             "conflict_acc", "all"])
    ap.add_argument("--best", action="store_true",
                    help="auto-pick the most illustrative window per case")
    ap.add_argument("--no-context", action="store_true",
                    help="skip the full-test macro-F1 context lines")
    args = ap.parse_args()

    for fname in ("reliability_fusion.joblib",
                  "unimodal_acc.joblib",
                  "unimodal_gyr.joblib"):
        if not (PRED / fname).exists():
            raise FileNotFoundError(
                f"{PRED / fname} not found — run scripts/train_fusion.py first.")

    print("Loading models and data ...")
    rf    = joblib.load(PRED / "reliability_fusion.joblib")
    clf_a = joblib.load(PRED / "unimodal_acc.joblib")
    clf_g = joblib.load(PRED / "unimodal_gyr.joblib")
    d     = load_har()
    print("Done.\n")

    ctx = {} if args.no_context else load_context()
    all_cases = ["clean", "drop_gyr", "drop_acc", "noise_gyr", "conflict_acc"]
    cases = all_cases if args.case == "all" else [args.case]

    if args.best:
        print("Picking the most illustrative window per case ...\n")
        best = {}
        for name in cases:
            i = pick_best(name, rf, clf_a, clf_g, d)
            best[name] = i
            run_case(name, rf, clf_a, clf_g, d, [i], ctx)
        (DEMO_DIR / "best_indices.json").write_text(
            json.dumps(best, indent=2))
        print(f"Best indices saved to {DEMO_DIR / 'best_indices.json'}")
    else:
        (DEMO_DIR / "sample_indices.json").write_text(
            json.dumps({"indices": SAMPLE_IDX, "window_seed": WINDOW_SEED},
                       indent=2))
        for name in cases:
            run_case(name, rf, clf_a, clf_g, d, SAMPLE_IDX, ctx)

    print("Demo complete.")
    print("For the recorded submission, capture this terminal output, or use")
    print("Windows Snipping Tool / OBS / ffmpeg to record the session.")


if __name__ == "__main__":
    main()