"""Tabular-branch preprocessing: column selection, winsorization, imputation, scaling."""

import re
from typing import Optional, List

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from cnm.config import cfg



def filter_tab_cols(tab_cols: List[str]) -> List[str]:
    pats = [re.compile(p, flags=re.IGNORECASE) for p in cfg.DROP_TAB_PATTERNS]
    kept, dropped = [], []
    for c in tab_cols:
        if any(p.search(c) for p in pats):
            dropped.append(c)
        else:
            kept.append(c)
    print(f"Tab leakage-guard: dropped {len(dropped)} cols by pattern; kept {len(kept)}")
    if dropped:
        print("Dropped examples:", dropped[:20])
    return kept


def _drop_non_tab_column(c: str, exact_drop: set) -> bool:
    # Merged columns can carry an _add suffix (e.g. age_add).
    base = c[:-4] if c.endswith("_add") else c
    return (c in exact_drop) or (base in exact_drop)


class TabWinsorizer:
    """Per-feature clipping bounds fitted on the training split."""
    def __init__(self, q: float = 0.005):
        self.q = float(q)
        self.lo: Optional[np.ndarray] = None
        self.hi: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray):
        q = self.q
        lo = np.nanquantile(X, q, axis=0)
        hi = np.nanquantile(X, 1.0 - q, axis=0)
        lo = np.where(np.isfinite(lo), lo, -np.inf)
        hi = np.where(np.isfinite(hi), hi, +np.inf)
        self.lo = lo.astype(np.float32)
        self.hi = hi.astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.lo is None or self.hi is None:
            return X
        Xc = X.copy()
        for j in range(Xc.shape[1]):
            col = Xc[:, j]
            mj = np.isfinite(col)
            if mj.any():
                col[mj] = np.clip(col[mj], self.lo[j], self.hi[j])
            Xc[:, j] = col
        return Xc


def fit_imputer_scaler(train_df: pd.DataFrame, tab_cols: List[str]):
    X = train_df[tab_cols].astype(float).replace([np.inf, -np.inf], np.nan).to_numpy()
    wins = TabWinsorizer(q=cfg.TAB_WINSOR_Q).fit(X)
    Xw = wins.transform(X)
    imputer = SimpleImputer(strategy="mean", add_indicator=True)
    X_imp = imputer.fit_transform(Xw)
    scaler = StandardScaler()
    scaler.fit(X_imp)
    return wins, imputer, scaler


def transform_tab(df: pd.DataFrame, tab_cols: List[str], wins: TabWinsorizer, imputer: SimpleImputer, scaler: StandardScaler):
    X = df[tab_cols].astype(float).replace([np.inf, -np.inf], np.nan).to_numpy()
    Xw = wins.transform(X)
    X_imp = imputer.transform(Xw)
    X_sc = scaler.transform(X_imp)
    return X_sc.astype(np.float32)
