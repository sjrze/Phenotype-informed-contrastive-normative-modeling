"""MRI loading and training-time augmentation."""


import numpy as np
import nibabel as nib
from skimage.transform import resize

import torch

from cnm.config import cfg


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
    return torch.tensor(v).unsqueeze(0).float()  # (1,D,H,W)


def augment_mri(mri: torch.Tensor) -> torch.Tensor:
    if torch.rand(1).item() < 0.5:
        mri = torch.flip(mri, dims=[3])
    if torch.rand(1).item() < 0.2:
        mri = torch.flip(mri, dims=[2])
    if torch.rand(1).item() < 0.8:
        scale = 1.0 + 0.1 * torch.randn(1).item()
        bias = 0.05 * torch.randn(1).item()
        mri = mri * scale + bias
    if torch.rand(1).item() < 0.8:
        mri = mri + 0.02 * torch.randn_like(mri)
    return torch.clamp(mri, 0.0, 1.0)
