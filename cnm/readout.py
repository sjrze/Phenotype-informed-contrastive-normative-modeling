"""Embedding extraction, ridge age readout and prediction export."""

import os
from typing import Dict, Tuple, Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

import torch
from torch.utils.data import DataLoader

from cnm.config import cfg, device
from cnm.datasets import MRIDatasetOnly


@torch.no_grad()
def extract_embeddings(
    embedder_forward: Callable[[torch.Tensor], torch.Tensor],
    df: pd.DataFrame,
    mri_cache: Dict[str, torch.Tensor],
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ds = MRIDatasetOnly(df, mri_cache, augment=False)
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        num_workers=cfg.NUM_WORKERS, pin_memory=True,
        persistent_workers= False,
    )
    embs, ages, diags, ids = [], [], [], []
    for mri, age, diag, ID in loader:
        mri = mri.to(device, non_blocking=True)
        z = embedder_forward(mri).detach().cpu().numpy()
        embs.append(z)
        ages.append(age.numpy())
        diags.append(diag.numpy())
        ids.extend(list(ID))
    return np.concatenate(embs), np.concatenate(ages), np.concatenate(diags), np.array(ids)


def fit_ridge_probe_on_train(emb_train: np.ndarray, age_train: np.ndarray) -> Ridge:
    mask = np.isfinite(age_train)
    if mask.sum() < 10:
        raise RuntimeError("Not enough finite ages to fit ridge probe.")
    reg = Ridge(alpha=cfg.RIDGE_ALPHA)
    reg.fit(emb_train[mask], age_train[mask])
    return reg


def predict_with_probe(reg: Ridge, emb: np.ndarray) -> np.ndarray:
    return reg.predict(emb).astype(float)


def build_pred_df_from_embeddings(tag: str, ids: np.ndarray, ages: np.ndarray, diags: np.ndarray, age_pred: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame({
        "ID": ids.astype(str),
        "age": ages.astype(float),
        "diag": diags.astype(int),
        "age_pred": age_pred.astype(float),
        "tag": tag,
    })
    df["BAG"] = df["age_pred"] - df["age"]
    df["age_bin"] = (df["age"] // cfg.AGE_BIN_WIDTH).astype(int) * cfg.AGE_BIN_WIDTH
    return df


def summarize_age_performance(df: pd.DataFrame) -> dict:
    valid = np.isfinite(df["age"].to_numpy())
    if valid.sum() < 10:
        return {"MAE": None, "bias": None, "r": None, "n": int(len(df)), "n_with_age": int(valid.sum())}
    y = df.loc[valid, "age"].to_numpy()
    p = df.loc[valid, "age_pred"].to_numpy()
    mae = float(mean_absolute_error(y, p))
    bias = float(np.mean(p - y))
    r = float(np.corrcoef(y, p)[0, 1]) if (len(y) > 2 and np.std(y) > 1e-8 and np.std(p) > 1e-8) else float("nan")
    return {"MAE": mae, "bias": bias, "r": r, "n": int(len(df)), "n_with_age": int(valid.sum())}


def _save_embedding_npz(name: str, ids, ages, diags, emb):
    fp = os.path.join(cfg.RUN_DIR, "results", "embeddings_npz", f"{name}.npz")
    np.savez_compressed(
        fp,
        ID=np.asarray(ids).astype(str),
        age=np.asarray(ages).astype(float),
        diag=np.asarray(diags).astype(int),
        emb=np.asarray(emb).astype(np.float32),
    )
    print("Saved:", fp)


def _extract_pair_on_dataframe(
    dataset_name: str,
    df: pd.DataFrame,
    cache: Dict[str, torch.Tensor],
    embed_A: Callable[[torch.Tensor], torch.Tensor],
    embed_B: Callable[[torch.Tensor], torch.Tensor],
    ridge_A: Ridge,
    ridge_B: Ridge,
):
    if df is None or len(df) == 0:
        return None

    embA, ageA, diagA, idsA = extract_embeddings(embed_A, df, cache)
    embB, ageB, diagB, idsB = extract_embeddings(embed_B, df, cache)

    if not np.array_equal(idsA.astype(str), idsB.astype(str)):
        raise RuntimeError(f"{dataset_name}: A/B embedding IDs are not identically ordered.")
    if not np.allclose(ageA, ageB, equal_nan=True):
        raise RuntimeError(f"{dataset_name}: A/B ages differ.")
    if not np.array_equal(diagA, diagB):
        raise RuntimeError(f"{dataset_name}: A/B diag labels differ.")

    if cfg.SAVE_EMBEDDINGS:
        _save_embedding_npz(f"A_latent__{dataset_name}", idsA, ageA, diagA, embA)
        _save_embedding_npz(f"B_latent__{dataset_name}", idsB, ageB, diagB, embB)

    predA = predict_with_probe(ridge_A, embA)
    predB = predict_with_probe(ridge_B, embB)

    dA = build_pred_df_from_embeddings(f"A_latent__{dataset_name}", idsA, ageA, diagA, predA)
    dB = build_pred_df_from_embeddings(f"B_latent__{dataset_name}", idsB, ageB, diagB, predB)

    paired = dA[["ID", "age", "diag", "age_pred", "BAG"]].rename(
        columns={"age_pred": "age_pred_A", "BAG": "BAG_A"}
    ).merge(
        dB[["ID", "age_pred", "BAG"]].rename(
            columns={"age_pred": "age_pred_B", "BAG": "BAG_B"}
        ),
        on="ID",
        how="inner",
        validate="one_to_one",
    )
    paired["delta_BAG_A_minus_B"] = paired["BAG_A"] - paired["BAG_B"]

    out_csv = os.path.join(cfg.RUN_DIR, "results", f"paired_age_BAG__{dataset_name}.csv")
    paired.to_csv(out_csv, index=False)

    return {
        "dataset": dataset_name,
        "n": int(len(paired)),
        "A": summarize_age_performance(dA),
        "B": summarize_age_performance(dB),
        "delta_BAG_mean": float(paired["delta_BAG_A_minus_B"].mean()),
        "delta_BAG_sd": float(paired["delta_BAG_A_minus_B"].std()),
    }
