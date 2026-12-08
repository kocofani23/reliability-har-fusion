# src/resources.py
"""Resource measurement helpers: latency, peak RAM, model size."""
import os
import time
import tracemalloc

import numpy as np


def measure_latency(predict_fn, *args, n_repeats=3):
    """Return mean / p50 / p95 wall-clock ms per call to predict_fn(*args).

    Caller supplies the full batch. To get per-window latency, divide by
    len(batch).
    """
    predict_fn(*args)  # warmup, discarded
    times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        predict_fn(*args)
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "mean_ms": float(np.mean(times)),
        "p50_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
    }


def measure_peak_ram(predict_fn, *args):
    """Peak extra RAM during predict_fn(*args), in MB."""
    tracemalloc.start()
    try:
        predict_fn(*args)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak / (1024.0 ** 2)


def model_size_mb(path):
    """On-disk size of a saved model, in MB."""
    return os.path.getsize(path) / (1024.0 ** 2)


def measure_system(name, predict_fn, args, n_windows, model_path=None):
    """Bundle all three resource measurements for one system."""
    lat = measure_latency(predict_fn, *args, n_repeats=3)
    peak = measure_peak_ram(predict_fn, *args)
    row = {
        "system": name,
        "n_windows": int(n_windows),
        "mean_ms_total": lat["mean_ms"],
        "p50_ms_total": lat["p50_ms"],
        "p95_ms_total": lat["p95_ms"],
        "mean_ms_per_window": lat["mean_ms"] / n_windows,
        "peak_ram_mb": peak,
    }
    if model_path is not None and os.path.exists(model_path):
        row["model_size_mb"] = model_size_mb(model_path)
    return row