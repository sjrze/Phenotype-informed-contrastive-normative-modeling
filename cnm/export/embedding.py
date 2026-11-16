"""MRI loading, encoder definitions and embedding extraction for trained models."""

import os
import pickle
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import nibabel as nib
from skimage.transform import resize
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from cnm.export.config import cfg, device


def _minmax01(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    mn = np.nanmin(x)
    mx = np.nanmax(x)
    if not np.isfinite(mn) or not np.isfinite(mx) or (mx - mn) < eps:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - mn) / (mx - mn + eps)).astype(np.float32)


def load_mri_volume(fp: str) -> torch.Tensor:
    v = nib.load(fp).get_fdata().astype(np.float32)
    v = resize(v, cfg.TARGET_SHAPE, preserve_range=True, anti_aliasing=True)
    v = _minmax01(v)
    return torch.tensor(v).unsqueeze(0).float()


def cast_emb_for_save(emb: np.ndarray) -> np.ndarray:
    return emb.astype(np.float16 if cfg.SAVE_EMBEDDINGS_AS_FLOAT16 else np.float32, copy=False)


class MRIDatasetOnly(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        mri = load_mri_volume(row.file_path)
        age = float(row.age) if pd.notna(row.age) else np.nan
        return mri, torch.tensor(age).float(), str(row.ID)


class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, s=1, dropout_p=0.1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, s, 1)
        self.bn1 = nn.BatchNorm3d(out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, 1, 1)
        self.bn2 = nn.BatchNorm3d(out_ch)
        self.short = nn.Conv3d(in_ch, out_ch, 1, s) if s != 1 else nn.Identity()
        self.drop = nn.Dropout(dropout_p) if dropout_p > 0 else nn.Identity()

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        return F.relu(h + self.short(x))


class ResNet3D18(nn.Module):
    def __init__(self, latent=1024, dropout_p=0.2):
        super().__init__()
        self.c1 = nn.Conv3d(1, 64, 7, 2, 3)
        self.b1 = nn.BatchNorm3d(64)
        self.p1 = nn.MaxPool3d(3, 2, 1)
        self.l1 = nn.Sequential(BasicBlock(64, 64, dropout_p=dropout_p), BasicBlock(64, 64, dropout_p=dropout_p))
        self.l2 = nn.Sequential(BasicBlock(64, 128, 2, dropout_p=dropout_p), BasicBlock(128, 128, dropout_p=dropout_p))
        self.l3 = nn.Sequential(BasicBlock(128, 256, 2, dropout_p=dropout_p), BasicBlock(256, 256, dropout_p=dropout_p))
        self.l4 = nn.Sequential(BasicBlock(256, 512, 2, dropout_p=dropout_p), BasicBlock(512, 512, dropout_p=dropout_p))
        self.avg = nn.AdaptiveAvgPool3d(1)
        self.dropout = nn.Dropout(p=dropout_p)
        self.fc = nn.Linear(512, latent)

    def forward(self, x):
        x = F.relu(self.b1(self.c1(x)))
        x = self.p1(x)
        x = self.l1(x)
        x = self.l2(x)
        x = self.l3(x)
        x = self.l4(x)
        x = self.avg(x).flatten(1)
        x = self.dropout(x)
        return self.fc(x)


class Projection(nn.Module):
    def __init__(self, d_in, d_out, dropout_p=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_in),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(d_in, d_out),
            nn.Dropout(dropout_p),
        )

    def forward(self, x):
        return self.net(x)


def load_pickle_if_exists(path: Optional[str]):
    if path is not None and os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return None


def must_exist(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return path


@torch.no_grad()
def extract_embeddings(embedder, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ds = MRIDatasetOnly(df)
    loader = DataLoader(
        ds,
        batch_size=cfg.BATCH,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=True,
        persistent_workers=False,
    )

    embs, ages, ids = [], [], []
    for mri, age, ID in loader:
        mri = mri.to(device, non_blocking=True)
        z = embedder(mri)
        if isinstance(z, torch.Tensor):
            z = z.detach().cpu().numpy()
        else:
            z = np.asarray(z)
        embs.append(z)
        ages.append(age.numpy())
        ids.extend(list(ID))

    return np.concatenate(embs, axis=0), np.concatenate(ages, axis=0), np.array(ids)
