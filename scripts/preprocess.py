# scripts/preprocess.py
"""Cache features for train/test into data/processed/."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import load_har
import numpy as np
from pathlib import Path
from src.data import load_har
from src.features import time_features, freq_features, quality_features

OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)

d = load_har()
for split in ("train", "test"):
    for mod in ("acc", "gyr"):
        x = d[split][mod]
        feats = np.concatenate(
            [time_features(x), freq_features(x), quality_features(x)], axis=1
        ).astype(np.float32)
        np.savez_compressed(OUT / f"{split}_{mod}.npz", X=feats,
                            y=d[split]["y"], subject=d[split]["subject"])
        print(split, mod, feats.shape)