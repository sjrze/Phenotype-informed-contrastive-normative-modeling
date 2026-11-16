"""Optional CNM sample-size matching to the DNM split sizes (not used in the paper)."""

from typing import Tuple

import numpy as np
import pandas as pd

from cnm.config import cfg



def _make_match_strata(df: pd.DataFrame, age_bin_width: int) -> pd.Series:
    """
    Strata for the optional CNM sample-size matching.

    Age bin (age_bin_width years), diag, sex if available, and the phenotype
    pattern across depression/anxiety/alcohol/stroke if available.
    """
    x = df.copy()

    age = pd.to_numeric(x["age"], errors="coerce")
    age_bin = np.floor(age / float(age_bin_width)) * float(age_bin_width)
    age_bin = pd.Series(age_bin, index=x.index).fillna(-9999).astype(int).astype(str)

    if "diag" in x.columns:
        diag = pd.to_numeric(x["diag"], errors="coerce").fillna(-1).astype(int).astype(str)
    else:
        diag = pd.Series(["NA"] * len(x), index=x.index)

    if "sex" in x.columns:
        sex = pd.to_numeric(x["sex"], errors="coerce").fillna(-1).astype(int).astype(str)
    else:
        sex = pd.Series(["NA"] * len(x), index=x.index)

    pheno_cols = [c for c in ["case_dep", "case_anx", "case_alc", "case_strk"] if c in x.columns]
    if pheno_cols:
        ph = x[pheno_cols].fillna(0).astype(int).astype(str).agg("".join, axis=1)
    else:
        ph = pd.Series(["NA"] * len(x), index=x.index)

    return age_bin + "|" + diag + "|" + sex + "|" + ph


def proportional_stratified_sample(
    df: pd.DataFrame,
    n_target: int,
    seed: int,
    age_bin_width: int = 5,
) -> pd.DataFrame:
    """
    Sample n_target rows without replacement, keeping stratum proportions.

    Uses largest-remainder allocation, so the size is exact and the result is
    deterministic for a given seed.
    """
    if n_target <= 0:
        raise ValueError("n_target must be > 0")
    if n_target > len(df):
        raise ValueError(f"Requested n_target={n_target}, but source has only {len(df)} rows.")
    if n_target == len(df):
        return df.copy().reset_index(drop=True)

    work = df.copy()
    work["_match_stratum"] = _make_match_strata(work, age_bin_width)

    counts = work["_match_stratum"].value_counts(sort=False).sort_index()
    ideal = counts.astype(float) * (float(n_target) / float(len(work)))
    alloc = np.floor(ideal).astype(int)

    # Largest remainder allocation with capacity checks.
    remaining = int(n_target - alloc.sum())
    frac = (ideal - alloc).sort_values(ascending=False)

    while remaining > 0:
        progressed = False
        for stratum in frac.index:
            if remaining <= 0:
                break
            if alloc.loc[stratum] < counts.loc[stratum]:
                alloc.loc[stratum] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            raise RuntimeError("Could not allocate exact stratified sample size.")

    rng = np.random.default_rng(seed)
    selected_idx = []
    for stratum in counts.index:
        k = int(alloc.loc[stratum])
        if k <= 0:
            continue
        idx = work.index[work["_match_stratum"] == stratum].to_numpy()
        chosen = rng.choice(idx, size=k, replace=False)
        selected_idx.extend(chosen.tolist())

    if len(selected_idx) != n_target:
        raise RuntimeError(f"Internal matching error: selected {len(selected_idx)} != target {n_target}")

    selected_idx = np.asarray(selected_idx)
    selected_idx = selected_idx[rng.permutation(len(selected_idx))]
    out = work.loc[selected_idx].drop(columns=["_match_stratum"]).reset_index(drop=True)
    return out


def match_modelA_splits_to_modelB(
    A_train_full: pd.DataFrame,
    A_val_full: pd.DataFrame,
    A_test_full: pd.DataFrame,
    B_train: pd.DataFrame,
    B_val: pd.DataFrame,
    B_test: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Downsample each CNM split to the size of the matching DNM split.

    Optional; not used in the paper. The mixed healthy/phenotype-positive
    composition of the CNM development population is kept.
    """
    targets = {
        "train": len(B_train),
        "val": len(B_val),
        "test": len(B_test),
    }
    sources = {
        "train": A_train_full,
        "val": A_val_full,
        "test": A_test_full,
    }

    out = {}
    for j, split in enumerate(["train", "val", "test"]):
        src = sources[split]
        n_target = targets[split]
        if len(src) < n_target:
            raise RuntimeError(
                f"Cannot size-match A_{split}: source n={len(src)} < B_{split} n={n_target}."
            )
        out[split] = proportional_stratified_sample(
            src,
            n_target=n_target,
            seed=cfg.SEED + cfg.MATCH_SEED_OFFSET + j,
            age_bin_width=cfg.MATCH_AGE_BIN_WIDTH,
        )

    assert len(out["train"]) == len(B_train)
    assert len(out["val"]) == len(B_val)
    assert len(out["test"]) == len(B_test)

    return out["train"], out["val"], out["test"]
