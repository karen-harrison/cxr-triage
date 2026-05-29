"""NIH ChestX-ray14 dataset wrapper.

Download instructions (one-time):
  1. Grab Data_Entry_2017_v2020.csv and the train/val/test split files
     from https://nihcc.app.box.com/v/ChestXray-NIHCC
  2. Download a subset of the images_*.tar.gz archives, extract into
     data/nih/images/.
  3. Point CSV_PATH and IMG_DIR below at the result.

For early prototyping, set SUBSET_N to e.g. 2000 to train on a small slice.
"""
from __future__ import annotations

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .config import DATA_DIR, IMG_SIZE, LABELS

CSV_PATH = DATA_DIR / "nih" / "sample_labels.csv"
IMG_DIR = DATA_DIR / "nih" / "sample" / "images"


def build_label_frame(csv_path=CSV_PATH, subset_n: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df[["Image Index", "Finding Labels"]].rename(
        columns={"Image Index": "image", "Finding Labels": "labels"}
    )
    for lab in LABELS:
        df[lab] = df["labels"].str.contains(lab).astype(int)
    if subset_n is not None:
        df = df.sample(n=subset_n, random_state=0).reset_index(drop=True)
    return df


def default_transforms(train: bool = False):
    base = [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
    if train:
        base = [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(degrees=5, translate=(0.05, 0.05)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    return transforms.Compose(base)


class CXRDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, img_dir=IMG_DIR, train: bool = False):
        self.frame = frame.reset_index(drop=True)
        self.img_dir = img_dir
        self.tf = default_transforms(train=train)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int):
        row = self.frame.iloc[idx]
        img = Image.open(self.img_dir / row["image"]).convert("L")
        x = self.tf(img)
        y = torch.tensor([row[l] for l in LABELS], dtype=torch.float32)
        return x, y
