"""Fine-tune DenseNet-121 on a subset of NIH ChestX-ray14.

Usage:
    python -m src.train --subset 2000 --epochs 5
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import BATCH_SIZE, EPOCHS, LR, OUTPUT_DIR, SEED
from .dataset import CXRDataset, build_label_frame
from .model import build_model


def run(subset: int | None, epochs: int) -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    df = build_label_frame(subset_n=subset)
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=SEED)
    val_df, test_df = train_test_split(test_df, test_size=0.5, random_state=SEED)

    train_ds = CXRDataset(train_df, train=True)
    val_ds = CXRDataset(val_df, train=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, num_workers=2)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    best_val = float("inf")
    for ep in range(epochs):
        model.train()
        train_losses = []
        for x, y in tqdm(train_loader, desc=f"epoch {ep+1}/{epochs}"):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                val_losses.append(loss_fn(model(x), y).item())

        train_mean = float(np.mean(train_losses))
        val_mean = float(np.mean(val_losses))
        print(f"epoch {ep+1}: train={train_mean:.4f} val={val_mean:.4f}")

        if val_mean < best_val:
            best_val = val_mean
            torch.save(model.state_dict(), OUTPUT_DIR / "best.pt")
            test_df.to_csv(OUTPUT_DIR / "test_split.csv", index=False)
            print(f"  saved best (val={best_val:.4f})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--subset", type=int, default=2000, help="None for full dataset")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    args = p.parse_args()
    run(args.subset, args.epochs)
