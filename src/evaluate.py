"""Evaluation: AUC + bootstrap CI, calibration curve, Brier, decision curve.

Usage:
    python -m src.evaluate
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score
from torch.utils.data import DataLoader

from .config import BATCH_SIZE, LABELS, OUTPUT_DIR
from .dataset import CXRDataset
from .model import build_model, load_weights


def predict(model, loader, device):
    ys, ps = [], []
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            probs = torch.sigmoid(model(x)).cpu().numpy()
            ps.append(probs)
            ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def bootstrap_auc(y, p, n_boot: int = 1000, seed: int = 0):
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n = len(y)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
    if not aucs:
        return float("nan"), float("nan"), float("nan")
    return float(np.mean(aucs)), float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def net_benefit(y_true, y_prob, thresholds):
    n = len(y_true)
    nb = []
    for t in thresholds:
        pred = y_prob >= t
        tp = np.sum((pred == 1) & (y_true == 1))
        fp = np.sum((pred == 1) & (y_true == 0))
        if t >= 1:
            nb.append(0.0)
            continue
        nb.append(tp / n - (fp / n) * (t / (1 - t)))
    return np.array(nb)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_weights(build_model(), OUTPUT_DIR / "best.pt").to(device)

    test_df = pd.read_csv(OUTPUT_DIR / "test_split.csv")
    loader = DataLoader(CXRDataset(test_df), batch_size=BATCH_SIZE, num_workers=2)
    y_true, y_prob = predict(model, loader, device)

    rows = []
    for i, lab in enumerate(LABELS):
        n_pos = int(y_true[:, i].sum())
        if len(np.unique(y_true[:, i])) < 2:
            print(f"[{lab}] only one class present in test split (n_pos={n_pos}); skipping metrics")
            rows.append({"label": lab, "auc": float("nan"), "auc_lo": float("nan"),
                         "auc_hi": float("nan"), "brier": float("nan"), "n_pos": n_pos})
            continue

        mean, lo, hi = bootstrap_auc(y_true[:, i], y_prob[:, i])
        brier = brier_score_loss(y_true[:, i], y_prob[:, i])
        rows.append({"label": lab, "auc": mean, "auc_lo": lo, "auc_hi": hi,
                     "brier": brier, "n_pos": n_pos})

        frac_pos, mean_pred = calibration_curve(y_true[:, i], y_prob[:, i], n_bins=10)
        np.savez(OUTPUT_DIR / f"calib_{lab}.npz", frac_pos=frac_pos, mean_pred=mean_pred)

        thresholds = np.linspace(0.01, 0.5, 50)
        nb = net_benefit(y_true[:, i], y_prob[:, i], thresholds)
        np.savez(OUTPUT_DIR / f"dca_{lab}.npz", thresholds=thresholds, net_benefit=nb)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUTPUT_DIR / "metrics.csv", index=False)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
