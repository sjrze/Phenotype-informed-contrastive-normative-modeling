"""Development splits, split diagnostics and manifest helpers."""

from typing import Dict, List, Any

import pandas as pd
from sklearn.model_selection import train_test_split

from cnm.config import cfg



def _development_split(src: pd.DataFrame, seed: int):
    """Split into 64/16/20 train/validation/test when TEST_SIZE = VAL_SPLIT = 0.20."""
    strat = src["diag"] if ("diag" in src.columns and src["diag"].nunique() > 1) else None
    trainval, test = train_test_split(
        src,
        test_size=cfg.TEST_SIZE,
        random_state=seed,
        stratify=strat,
    )
    strat2 = trainval["diag"] if ("diag" in trainval.columns and trainval["diag"].nunique() > 1) else None
    train, val = train_test_split(
        trainval,
        test_size=cfg.VAL_SPLIT,
        random_state=seed,
        stratify=strat2,
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def split_diagnostics(name: str, df: pd.DataFrame) -> Dict[str, Any]:
    d: Dict[str, Any] = {"name": name, "n": int(len(df))}
    if "age" in df.columns:
        age = pd.to_numeric(df["age"], errors="coerce")
        d["age_mean"] = float(age.mean())
        d["age_sd"] = float(age.std())
        d["age_min"] = float(age.min())
        d["age_max"] = float(age.max())
    for c in ["diag", "sex", "case_dep", "case_anx", "case_alc", "case_strk", "case_any"]:
        if c in df.columns:
            v = pd.to_numeric(df[c], errors="coerce")
            d[f"{c}_mean"] = float(v.mean())
            d[f"{c}_sum"] = int(v.fillna(0).sum())
    if "site" in df.columns:
        d["n_sites"] = int(df["site"].nunique(dropna=True))
    return d


def _ordered_subset_by_ids(df: pd.DataFrame, ids: List[str], name: str) -> pd.DataFrame:
    """Return the rows of ``df`` for ``ids`` in the order stored in the manifest."""
    x = df.copy()
    x["ID"] = x["ID"].astype(str)
    if x["ID"].duplicated().any():
        dup = int(x["ID"].duplicated().sum())
        raise RuntimeError(f"{name}: internal dataframe has {dup} duplicated IDs; aborting.")
    idx = x.set_index("ID", drop=False)
    ids = [str(i) for i in ids]
    missing = [i for i in ids if i not in idx.index]
    if missing:
        raise RuntimeError(f"{name}: {len(missing)} manifest IDs are missing after rebuilding dataframe. Examples: {missing[:10]}")
    out = idx.loc[ids].reset_index(drop=True)
    if len(out) != len(ids):
        raise RuntimeError(f"{name}: expected {len(ids)} rows, got {len(out)}")
    return out


def _manifest_ids(manifest: Dict[str, Any], candidates: List[str], label: str) -> List[str]:
    for key in candidates:
        if key in manifest:
            ids = [str(x).strip() for x in manifest[key]]
            print(f"Manifest {label}: using key '{key}' with n={len(ids)}")
            return ids
    raise KeyError(f"Could not find {label} IDs in manifest. Tried keys: {candidates}")


def _assert_same_healthy_population(A_train, A_val, A_test):
    expected = (7815, 1954, 2443)
    got = (len(A_train), len(A_val), len(A_test))
    if got != expected:
        raise RuntimeError(
            f"Healthy-only CNM must use the DNM split {expected}; got {got}. "
            "Check the training manifest."
        )

    all_ids = []
    for name, df in [("train", A_train), ("val", A_val), ("test", A_test)]:
        if df["ID"].astype(str).duplicated().any():
            raise RuntimeError(f"{name}: duplicated IDs")
        if "diag" in df.columns and not (pd.to_numeric(df["diag"], errors="coerce").fillna(1) == 0).all():
            raise RuntimeError(f"{name}: contains diag != 0; this is not strict healthy-only CNM")
        if "case_any" in df.columns and not (pd.to_numeric(df["case_any"], errors="coerce").fillna(1) == 0).all():
            raise RuntimeError(f"{name}: contains phenotype-positive case_any != 0")
        all_ids.extend(df["ID"].astype(str).tolist())

    if len(set(all_ids)) != 12212:
        raise RuntimeError(
            f"Expected 12,212 unique strict-healthy DNM development IDs across train/val/test; "
            f"got {len(set(all_ids))}."
        )
