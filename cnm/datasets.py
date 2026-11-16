"""PyTorch datasets for CNM (MRI + tabular) and DNM (MRI only)."""

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

import torch
from torch.utils.data import Dataset

from cnm.config import cfg
from cnm.mri import augment_mri, load_mri_volume
from cnm.tabular import TabWinsorizer, transform_tab
from cnm.utils import _cache_put


class MRI_Tab_Dataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        tab_cols: List[str],
        wins: TabWinsorizer,
        imputer: SimpleImputer,
        scaler: StandardScaler,
        mri_cache: Dict[str, torch.Tensor],
        augment: bool = False,
    ):
        self.df = df.reset_index(drop=True)
        self.mri_cache = mri_cache
        self.augment = augment
        self.tabs = transform_tab(self.df, tab_cols, wins, imputer, scaler)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        ID = str(row.ID)
        fp = row.file_path

        if ID in self.mri_cache:
            mri = self.mri_cache[ID]
        else:
            mri = load_mri_volume(fp)
            _cache_put(self.mri_cache, ID, mri, cfg.MAX_MRI_CACHE_ITEMS)

        if self.augment:
            mri = augment_mri(mri)

        tab = torch.tensor(self.tabs[i]).float()
        age = torch.tensor(float(row.age)).float()
        return mri, tab, age, ID


class MRIDatasetOnly(Dataset):
    def __init__(self, df: pd.DataFrame, mri_cache: Dict[str, torch.Tensor], augment: bool = False):
        self.df = df.reset_index(drop=True)
        self.mri_cache = mri_cache
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        ID = str(row.ID)
        fp = row.file_path

        if ID in self.mri_cache:
            mri = self.mri_cache[ID]
        else:
            mri = load_mri_volume(fp)
            _cache_put(self.mri_cache, ID, mri, cfg.MAX_MRI_CACHE_ITEMS)

        if self.augment:
            mri = augment_mri(mri)

        age = float(row.age) if "age" in self.df.columns else np.nan
        diag = int(row.diag) if "diag" in self.df.columns else 0
        return mri, torch.tensor(age).float(), torch.tensor(diag).long(), ID
