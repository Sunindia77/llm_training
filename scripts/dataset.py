"""
Reusable LMDataset and factory function.

Usage from any training script:
    from dataset import get_dataloaders_from_meta

    train_loader, val_loader, meta = get_dataloaders_from_meta()
"""

import os, json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class LMDataset(Dataset):
    """
    Memory-mapped language-model dataset.
    Reads from a (N, SEQ_LEN) uint16 .npy file on disk.
    Each __getitem__ returns (x, y) where y = x shifted right by 1
    for standard next-token-prediction training.
    """

    def __init__(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Processed data not found: {path}\n"
                "Run scripts/preprocess.py first."
            )
        # mmap_mode='r' avoids loading the whole array into RAM
        self.data = np.load(path, mmap_mode="r")
        self.seq_len = self.data.shape[1]

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        row = torch.from_numpy(self.data[idx].astype(np.int64))
        return row[:-1], row[1:]   # (input_ids, labels)

    def __repr__(self) -> str:
        return (
            f"LMDataset(n={len(self):,}, seq_len={self.seq_len}, "
            f"dtype=uint16, mmap=True)"
        )


def get_dataloaders(
    train_path: str,
    val_path: str,
    batch_size: int = 8,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader]:
    train_ds = LMDataset(train_path)
    val_ds   = LMDataset(val_path)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    return train_loader, val_loader


def get_dataloaders_from_meta(
    meta_path: str | None = None,
    batch_size: int | None = None,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, dict]:
    """
    Load dataloaders using the meta.json written by preprocess.py.
    Returns (train_loader, val_loader, meta_dict).
    """
    if meta_path is None:
        # default location relative to this file
        here = os.path.dirname(os.path.abspath(__file__))
        meta_path = os.path.join(
            here, "..", "data", "processed", "wikitext103", "meta.json"
        )
    meta_path = os.path.normpath(meta_path)
    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"meta.json not found at {meta_path}\n"
            "Run scripts/preprocess.py first."
        )

    with open(meta_path) as f:
        meta = json.load(f)

    bs = batch_size or meta["batch_size"]
    train_loader, val_loader = get_dataloaders(
        meta["train_path"], meta["val_path"],
        batch_size=bs, num_workers=num_workers,
    )
    return train_loader, val_loader, meta
