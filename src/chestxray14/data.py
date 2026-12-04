"""NIH ChestX-ray14 metadata discovery, patient split, and data loaders."""
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from .config import LABELS

def discover_dataset(data_root):
    root = Path(data_root)
    candidates = list(root.rglob("Data_Entry_2017.csv"))
    if not candidates:
        candidates = list(root.rglob("Data_Entry_2017*.csv"))
    if not candidates:
        candidates = list(root.rglob("sample_labels.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"No Data_Entry_2017.csv or sample_labels.csv found below {root}"
        )
    csv_path = candidates[0]
    frame = pd.read_csv(csv_path)
    required = {"Image Index", "Finding Labels", "Patient ID"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Metadata missing columns: {sorted(missing)}")

    image_index = {}
    extensions = {".png", ".jpg", ".jpeg"}
    for directory, _, filenames in os.walk(root):
        for filename in filenames:
            if Path(filename).suffix.lower() in extensions:
                image_index.setdefault(filename, str(Path(directory) / filename))
    frame["image_path"] = frame["Image Index"].map(image_index)
    before = len(frame)
    frame = frame.dropna(subset=["image_path"]).copy().reset_index(drop=True)
    frame["Patient ID"] = frame["Patient ID"].astype(str)
    if len(frame) < before:
        warnings.warn(f"{before-len(frame)} metadata rows had no matching image file.")
    if len(frame) < 10000:
        warnings.warn("Fewer than 10,000 images found; verify that the full dataset is attached.")
    targets = np.asarray(frame["Finding Labels"].map(encode_labels).tolist(), dtype=np.float32)
    return csv_path, frame, targets

def encode_labels(label_string):
    present = set(str(label_string).split("|"))
    return [float(label in present) for label in LABELS]

def patient_disjoint_split(frame, targets, seed=42, output_dir=None):
    groups = frame["Patient ID"].astype(str).values
    indices = np.arange(len(frame))
    first = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, remainder_idx = next(first.split(indices, groups=groups))
    second = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
    val_rel, test_rel = next(second.split(remainder_idx, groups=groups[remainder_idx]))
    val_idx, test_idx = remainder_idx[val_rel], remainder_idx[test_rel]

    patient_sets = [set(groups[idx]) for idx in (train_idx, val_idx, test_idx)]
    assert patient_sets[0].isdisjoint(patient_sets[1])
    assert patient_sets[0].isdisjoint(patient_sets[2])
    assert patient_sets[1].isdisjoint(patient_sets[2])

    support = pd.DataFrame({
        "train": targets[train_idx].sum(axis=0).astype(int),
        "validation": targets[val_idx].sum(axis=0).astype(int),
        "test": targets[test_idx].sum(axis=0).astype(int),
    }, index=LABELS)
    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        split_frame = frame[["Image Index", "Patient ID"]].copy()
        split_frame["split"] = ""
        split_frame.loc[train_idx, "split"] = "train"
        split_frame.loc[val_idx, "split"] = "validation"
        split_frame.loc[test_idx, "split"] = "test"
        split_frame.to_csv(out / "patient_disjoint_splits.csv", index=False)
        support.to_csv(out / "split_positive_support.csv")
    return train_idx, val_idx, test_idx, support

class ChestXrayDataset(Dataset):
    def __init__(self, frame, targets, transform):
        self.frame = frame.reset_index(drop=True)
        self.targets = targets
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(row["image_path"]) as image:
            image = image.convert("RGB")
        image = self.transform(image)
        target = torch.tensor(self.targets[index], dtype=torch.float32)
        return image, target, row["Image Index"], row["Patient ID"]

def build_loaders(frame, targets, train_idx, val_idx, test_idx, config, device):
    size = config["image_size"]
    train_transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomRotation(degrees=5),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    datasets = [
        ChestXrayDataset(frame.iloc[train_idx], targets[train_idx], train_transform),
        ChestXrayDataset(frame.iloc[val_idx], targets[val_idx], eval_transform),
        ChestXrayDataset(frame.iloc[test_idx], targets[test_idx], eval_transform),
    ]
    kwargs = {
        "batch_size": config["batch_size"],
        "num_workers": config["num_workers"],
        "pin_memory": device.type == "cuda",
        "persistent_workers": config["num_workers"] > 0,
    }
    return (
        DataLoader(datasets[0], shuffle=True, **kwargs),
        DataLoader(datasets[1], shuffle=False, **kwargs),
        DataLoader(datasets[2], shuffle=False, **kwargs),
    )
