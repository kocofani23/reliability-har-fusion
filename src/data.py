# src/data.py
"""Load UCI HAR raw inertial signals and build a subject-disjoint split."""
from pathlib import Path
import numpy as np

RAW = Path("data/raw/UCI HAR Dataset")
ACTIVITIES = {
    1: "WALKING", 2: "WALKING_UPSTAIRS", 3: "WALKING_DOWNSTAIRS",
    4: "SITTING", 5: "STANDING", 6: "LAYING",
}

def _load_split(split: str):
    base = RAW / split
    sig = base / "Inertial Signals"
    def load6(prefix):
        axes = []
        for ax in ("x", "y", "z"):
            f = sig / f"{prefix}_{ax}_{split}.txt"
            axes.append(np.loadtxt(f))
        return np.stack(axes, axis=-1)  # (N, 128, 3)
    acc = load6("body_acc")
    gyr = load6("body_gyro")
    y = np.loadtxt(base / f"y_{split}.txt").astype(int) - 1  # 0-indexed
    subj = np.loadtxt(base / f"subject_{split}.txt").astype(int)
    return acc, gyr, y, subj

def load_har():
    """Returns dict with train/test acc, gyr, y, subject."""
    out = {}
    for split in ("train", "test"):
        acc, gyr, y, subj = _load_split(split)
        out[split] = dict(acc=acc, gyr=gyr, y=y, subject=subj)
    return out