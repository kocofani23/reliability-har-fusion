# scripts/make_tables_figures.py
"""Post-process CSVs + jsons into report tables, figures, and a summary.md."""
import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TABLES = Path("results/tables")
FIGS = Path("results/figures")
PRED = Path("results/predictions")
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "figure.figsize": (7, 4), "figure.dpi": 150, "savefig.bbox": "tight",
})

SYSTEM_ORDER = ["unimodal_acc", "unimodal_gyr", "early_fusion", "late_avg", "reliability_fusion"]
NICE = {
    "unimodal_acc": "Unimodal (acc)",
    "unimodal_gyr": "Unimodal (gyr)",
    "early_fusion": "Early fusion",
    "late_avg": "Late-avg",
    "reliability_fusion": "Reliability fusion",
}


def load_csv(name):
    p = TABLES / name
    if not p.exists():
        print(f"  MISSING {p}"); return None
    return pd.read_csv(p)


def load_json(name):
    p = PRED / name
    if not p.exists():
        print(f"  MISSING {p}"); return None
    with open(p) as f:
        return json.load(f)


# ------------------------------------------------------------------ clean baselines
def table_clean():
    rows = []
    for name in ("unimodal_acc", "unimodal_gyr"):
        d = load_json(f"{name}_metrics.json")
        if d:
            rows.append({"system": NICE[name], **d})
    bl = load_json("baselines_metrics.json")
    if bl:
        for k, v in bl.items():
            rows.append({"system": NICE.get(k, k), **v})
    fm = load_json("fusion_metrics.json")
    if fm:
        rows.append({"system": NICE["reliability_fusion"], **fm["fusion"]})
    if not rows:
        return None
    df = pd.DataFrame(rows)[["system", "acc", "macro_f1", "ece"]]
    df.to_csv(TABLES / "table_clean.csv", index=False)
    print("  table_clean.csv", df.shape)
    return df


# ------------------------------------------------------------------ degradation
def table_degradation(de_df):
    if de_df is None:
        return None
    wide = de_df.pivot_table(index=["degradation", "severity"],
                             columns="system", values="macro_f1")
    wide = wide[[c for c in SYSTEM_ORDER if c in wide.columns]]
    wide.columns = [NICE[c] for c in wide.columns]
    wide = wide.reset_index()
    wide.to_csv(TABLES / "table_degradation.csv", index=False)
    print("  table_degradation.csv", wide.shape)

    fig, ax = plt.subplots(figsize=(9, 5))
    shown = ["clean", "drop_acc", "drop_gyr", "noise_acc", "noise_gyr",
             "bias_acc", "bias_gyr", "shift_acc", "shift_gyr",
             "sat_acc", "sat_gyr", "conflict_acc", "conflict_gyr"]
    sub = de_df[de_df["system"].isin(["late_avg", "reliability_fusion"])]
    sub = sub[sub["degradation"].isin(shown)]
    labels = []
    late_vals, rel_vals = [], []
    for deg in shown:
        for sev in ["0", "mild", "moderate", "severe"]:
            m = sub[(sub["degradation"] == deg) & (sub["severity"] == sev)]
            if m.empty: continue
            labels.append(f"{deg}\n{sev}" if sev != "0" else deg)
            late_vals.append(m[m["system"] == "late_avg"]["macro_f1"].iloc[0])
            rel_vals.append(m[m["system"] == "reliability_fusion"]["macro_f1"].iloc[0])

    x = np.arange(len(labels))
    w = 0.4
    ax.bar(x - w/2, late_vals, w, label="Late-avg", color="#888")
    ax.bar(x + w/2, rel_vals, w, label="Reliability fusion", color="#2a6")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Macro-F1 across degradation grid (late-average vs reliability fusion)")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 1.0)
    fig.savefig(FIGS / "fig_degradation_bars.png")
    plt.close(fig)
    print("  fig_degradation_bars.png")

    # severity curves
    for deg_base, title in [("noise_acc", "Accelerometer noise"),
                            ("noise_gyr", "Gyroscope noise")]:
        fig, ax = plt.subplots(figsize=(6, 4))
        sevs = ["mild", "moderate", "severe"]
        for sysname, color, lbl in [("late_avg", "#888", "Late-avg"),
                                     ("reliability_fusion", "#2a6", "Reliability fusion")]:
            vals = []
            for s in sevs:
                m = de_df[(de_df["degradation"] == deg_base) &
                          (de_df["severity"] == s) & (de_df["system"] == sysname)]
                vals.append(m["macro_f1"].iloc[0] if not m.empty else np.nan)
            ax.plot(sevs, vals, marker="o", color=color, label=lbl)
        ax.set_ylabel("Macro-F1"); ax.set_ylim(0, 1.0)
        ax.set_title(f"Degradation curve: {title}")
        ax.legend(); ax.grid(alpha=0.3)
        fig.savefig(FIGS / f"fig_curve_{deg_base}.png")
        plt.close(fig)
        print(f"  fig_curve_{deg_base}.png")
    return wide


# ------------------------------------------------------------------ ablation
def table_ablation(ab_df):
    if ab_df is None:
        return None
    wide = ab_df.pivot_table(index=["degradation", "severity"],
                             columns="system", values="macro_f1")
    cols = ["late_avg", "full", "no_conflict", "no_quality"]
    wide = wide[[c for c in cols if c in wide.columns]].reset_index()
    wide = wide.rename(columns={"late_avg": "late", "full": "full",
                                "no_conflict": "full_minus_conflict",
                                "no_quality": "full_minus_quality"})
    wide["delta_conflict"] = wide["full_minus_conflict"] - wide["full"]
    wide["delta_quality"]  = wide["full_minus_quality"]  - wide["full"]
    wide.to_csv(TABLES / "table_ablation.csv", index=False)
    print("  table_ablation.csv", wide.shape)

    # compact bar figure for the four headline cases
    cases = [("drop_acc", "severe"), ("drop_gyr", "severe"),
             ("bias_gyr", "severe"), ("shift_gyr", "moderate")]
    systems = ["late_avg", "full", "no_conflict", "no_quality"]
    colors  = ["#888", "#2a6", "#c63", "#36c"]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(cases)); w = 0.2
    for i, (sysname, color) in enumerate(zip(systems, colors)):
        vals = []
        for deg, sev in cases:
            m = ab_df[(ab_df["degradation"] == deg) & (ab_df["severity"] == sev) &
                      (ab_df["system"] == sysname)]
            vals.append(m["macro_f1"].iloc[0] if not m.empty else np.nan)
        ax.bar(x + (i - 1.5) * w, vals, w, label=sysname, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{d}\n({s})" for d, s in cases], fontsize=9)
    ax.set_ylabel("Macro-F1"); ax.set_ylim(0, 1.0)
    ax.set_title("Ablation of reliability-head components on key degradations")
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(FIGS / "fig_ablation_bars.png")
    plt.close(fig)
    print("  fig_ablation_bars.png")
    return wide


# ------------------------------------------------------------------ resources
def table_resources():
    res = load_json("resources_all.json")
    if not res:
        return None
    rows = []
    for name, r in res.items():
        rows.append({
            "system": NICE.get(name, name),
            "us_per_window": r.get("mean_ms_per_window", np.nan) * 1000,
            "peak_ram_mb": r.get("peak_ram_mb", np.nan),
            "model_size_mb": r.get("model_size_mb", np.nan),
        })
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "table_resources.csv", index=False)
    print("  table_resources.csv", df.shape)
    return df


# ------------------------------------------------------------------ summary.md
def summary(clean, deg, abl, res):
    lines = ["# Auto-generated results summary\n"]
    if clean is not None:
        lines.append("## Clean test set\n")
        lines.append(clean.to_markdown(index=False, floatfmt=".3f") + "\n")
    if deg is not None:
        head = deg[deg["degradation"].isin(
            ["clean", "drop_acc", "drop_gyr", "noise_gyr", "bias_gyr", "shift_gyr"])]
        lines.append("## Key degradation rows (macro-F1)\n")
        lines.append(head.to_markdown(index=False, floatfmt=".3f") + "\n")
    if abl is not None:
        head = abl[abl["degradation"].isin(
            ["drop_acc", "drop_gyr", "noise_gyr", "bias_gyr", "shift_gyr", "clean"])]
        lines.append("## Ablation (macro-F1 and deltas)\n")
        lines.append(head.to_markdown(index=False, floatfmt=".3f") + "\n")
    if res is not None:
        lines.append("## Resource measurements\n")
        lines.append(res.to_markdown(index=False, floatfmt=".2f") + "\n")
    (Path("results") / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("  summary.md")


def main():
    print("Reading CSVs and jsons ...")
    de_df = load_csv("degradation_eval.csv")
    ab_df = load_csv("ablation_eval.csv")

    print("\nTables:")
    clean = table_clean()
    deg = table_degradation(de_df)
    abl = table_ablation(ab_df)
    res = table_resources()

    print("\nSummary:")
    summary(clean, deg, abl, res)
    print("\nAll outputs in", TABLES, "and", FIGS)


if __name__ == "__main__":
    main()