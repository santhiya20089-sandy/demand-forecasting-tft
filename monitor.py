"""Drift detection (PSI + KS) and retraining trigger on accuracy decay."""
import subprocess
import numpy as np
from scipy.stats import ks_2samp
from data import load_data, wmape

WMAPE_LIMIT = 0.25
PSI_LIMIT = 0.2
DRIFT_COLS = ["price", "competitor_price", "web_trend", "macro_index"]


def psi(ref, cur, bins=10):
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref) + 1e-6
    c = np.histogram(cur, edges)[0] / len(cur) + 1e-6
    return float(np.sum((c - r) * np.log(c / r)))


def check_drift(df, window=60):
    cut = df.time_idx.max() - window
    ref, cur = df[df.time_idx <= cut], df[df.time_idx > cut]
    report = {}
    for c in DRIFT_COLS:
        report[c] = {"psi": psi(ref[c], cur[c]), "ks_p": float(ks_2samp(ref[c], cur[c]).pvalue)}
    return report


def should_retrain(report, recent_wmape=None):
    drifted = [c for c, v in report.items() if v["psi"] > PSI_LIMIT]
    return bool(drifted) or (recent_wmape is not None and recent_wmape > WMAPE_LIMIT)


if __name__ == "__main__":
    rep = check_drift(load_data())
    for k, v in rep.items():
        print(f"{k:18s} PSI={v['psi']:.3f}  KS p={v['ks_p']:.3f}")
    if should_retrain(rep):
        print("Drift detected -> retraining")
        subprocess.run(["python", "train_tft.py"], check=True)
    else:
        print("No retraining needed")
