#!/usr/bin/env python3
"""Train CNM (Model A) and DNM (Model B) on the NAKO development data.

CNM: 3D ResNet MRI encoder and tabular MLP encoder, trained with a
tabular-neighbour contrastive loss (weight 1.0), a participant-paired
contrastive loss (0.05), auxiliary age MSE (0.001), masked tabular
reconstruction (0.1) and variance regularization (0.001). CNM is developed on
healthy and phenotype-positive participants.

DNM: the same MRI encoder trained with age MSE on strict healthy controls.

Both models use a 64/16/20 train/validation/development-test split. Ridge age
readouts for both latent spaces are fitted on the DNM training controls.
Outputs: model weights, ridge readouts, the split manifest
(results/training_manifest.json) and latent embeddings.

Paths are read from environment variables; see paths.env.example.
"""

import os
import pickle
import json
from typing import Dict

import numpy as np
import pandas as pd

import torch
from torch.utils.data import DataLoader

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cnm.config import cfg, device  # noqa: E402
from cnm.data import build_for2107_dataframe, build_internal_dataframe, build_ukb_dataframe  # noqa: E402
from cnm.datasets import MRIDatasetOnly, MRI_Tab_Dataset  # noqa: E402
from cnm.matching import match_modelA_splits_to_modelB  # noqa: E402
from cnm.models import AgeHead, Projection, ResNet3D18, TabDecoder, TabMLP  # noqa: E402
from cnm.readout import _extract_pair_on_dataframe, extract_embeddings, fit_ridge_probe_on_train  # noqa: E402
from cnm.splits import _development_split, split_diagnostics  # noqa: E402
from cnm.tabular import _drop_non_tab_column, filter_tab_cols, fit_imputer_scaler, transform_tab  # noqa: E402
from cnm.training import train_modelA_clip, train_modelB_mri_age  # noqa: E402
from cnm.utils import set_seed  # noqa: E402

RUN_TAG = "SIZE_MATCHED_A_vs_B_LATENT" if cfg.MATCH_MODEL_A_TO_MODEL_B_SAMPLE_SIZE else "FULL_A_vs_B_LATENT"
RUN_DIR = os.path.join(cfg.OUT_DIR, RUN_TAG)
cfg.RUN_DIR = RUN_DIR
os.makedirs(RUN_DIR, exist_ok=True)
os.makedirs(os.path.join(RUN_DIR, "models"), exist_ok=True)
os.makedirs(os.path.join(RUN_DIR, "results"), exist_ok=True)
os.makedirs(os.path.join(RUN_DIR, "results", "embeddings_npz"), exist_ok=True)

set_seed(cfg.SEED, cfg.DETERMINISTIC)


def main():
    print("\n" + "=" * 100)
    print("CNM A-LATENT vs DNM B-LATENT — DEVELOPMENT SAMPLE-SIZE SENSITIVITY")
    print("Input addresses are unchanged. Only A latent and B latent are exported downstream.")
    print("=" * 100)
    print("RUN_DIR:", RUN_DIR)
    print("MATCH_MODEL_A_TO_MODEL_B_SAMPLE_SIZE =", cfg.MATCH_MODEL_A_TO_MODEL_B_SAMPLE_SIZE)

    # Build NAKO development dataframe
    df_all = build_internal_dataframe()

    add = pd.read_csv(os.environ.get("NAKO_TABULAR_CSV", "<NAKO_TABULAR_CSV>"))

    df_all["ID"] = df_all["ID"].astype(str).str.strip()
    add["ID"] = add["ID"].astype(str).str.strip()
    add["ID"] = add["ID"].str.replace(r"\.0$", "", regex=True)

    df_all = df_all.merge(add, on="ID", how="left", suffixes=("", "_add"))
    print(f"Internal dataset size after covariate/tabular merge: {len(df_all)}")

    matched = df_all.filter(regex=r"_add$").notna().any(axis=1).sum()
    print(f"Rows with at least one matched 'add' feature: {matched} / {len(df_all)}")

    # Identifiers, labels and covariates are not tabular inputs.
    exact_non_tab = {
        "ID", "file_path", "diag", "diagnosis", "age", "age_bin", "label",
        "case_dep", "case_anx", "case_alc", "case_strk", "case_any",
        "sex", "site",
        "TIV", "eTIV", "eTIV_calculated",
    }
    tab_cols_all = [
        c for c in df_all.columns
        if not _drop_non_tab_column(c, exact_non_tab)
    ]
    tab_cols = filter_tab_cols(tab_cols_all)
    if len(tab_cols) == 0:
        raise RuntimeError("No tabular columns remain for Model A.")

    print(f"Final candidate Model-A tabular columns: {len(tab_cols)}")
    pd.Series(tab_cols, name="tabular_feature").to_csv(
        os.path.join(RUN_DIR, "results", "modelA_tabular_columns.csv"),
        index=False,
    )
    if len(tab_cols) != 125:
        print(
            "WARNING: this run found", len(tab_cols),
            "tabular columns (expected 125). Check results/modelA_tabular_columns.csv."
        )

    df_h = df_all[df_all["diag"] == 0].reset_index(drop=True)
    df_p = df_all[df_all["diag"] == 1].reset_index(drop=True)
    df_ctrl_strict = df_all[
        (df_all["diag"] == 0) & (df_all["case_any"] == 0)
    ].reset_index(drop=True)

    print(f"Internal healthy: {len(df_h)} | Internal patients: {len(df_p)}")
    print(f"Internal strict controls: {len(df_ctrl_strict)}")

    if len(df_ctrl_strict) < 50:
        raise RuntimeError("Strict-control source is unexpectedly small.")

    # DNM (Model B) split on the strict healthy controls.
    if cfg.TRAIN_MODEL_B_WITH_PATIENTS:
        srcB = df_all.copy()
        print("WARNING: Model B is configured to include patients.")
    else:
        srcB = df_ctrl_strict.copy()

    B_train, B_val, B_test = _development_split(srcB, cfg.SEED)
    print(
        f"Model-B split: total={len(srcB)} | "
        f"train={len(B_train)} val={len(B_val)} test={len(B_test)}"
    )

    # Expected split for 12,212 controls: 7,815 / 1,954 / 2,443.
    if len(srcB) == 12212:
        expected_B = (7815, 1954, 2443)
        got_B = (len(B_train), len(B_val), len(B_test))
        if got_B != expected_B:
            raise RuntimeError(f"B split mismatch: expected {expected_B}, got {got_B}")

    # CNM (Model A) split on the full development population.
    srcA = df_all.copy() if cfg.TRAIN_MODEL_A_WITH_PATIENTS else df_ctrl_strict.copy()
    A_train_full, A_val_full, A_test_full = _development_split(srcA, cfg.SEED)

    print(
        f"Model-A FULL split: total={len(srcA)} | "
        f"train={len(A_train_full)} val={len(A_val_full)} test={len(A_test_full)}"
    )

    # Expected split for 30,255 participants: 19,363 / 4,841 / 6,051.
    if len(srcA) == 30255:
        expected_A = (19363, 4841, 6051)
        got_A = (len(A_train_full), len(A_val_full), len(A_test_full))
        if got_A != expected_A:
            raise RuntimeError(f"A full split mismatch: expected {expected_A}, got {got_A}")

    if cfg.MATCH_MODEL_A_TO_MODEL_B_SAMPLE_SIZE:
        A_train, A_val, A_test = match_modelA_splits_to_modelB(
            A_train_full, A_val_full, A_test_full,
            B_train, B_val, B_test,
        )
        print(
            f"Model-A SIZE-MATCHED split: "
            f"train={len(A_train)} val={len(A_val)} test={len(A_test)}"
        )
    else:
        A_train, A_val, A_test = A_train_full, A_val_full, A_test_full
        print("Model-A uses its FULL development sample.")

    # Only relevant when sample-size matching is enabled.
    if cfg.MATCH_MODEL_A_TO_MODEL_B_SAMPLE_SIZE:
        assert len(A_train) == len(B_train)
        assert len(A_val) == len(B_val)
        assert len(A_test) == len(B_test)

    # Save the split manifest and composition diagnostics.
    split_frames = {
        "A_train_full": A_train_full,
        "A_val_full": A_val_full,
        "A_test_full": A_test_full,
        "A_train_used": A_train,
        "A_val_used": A_val,
        "A_test_used": A_test,
        "B_train": B_train,
        "B_val": B_val,
        "B_test": B_test,
    }

    diag_rows = [split_diagnostics(k, v) for k, v in split_frames.items()]
    pd.DataFrame(diag_rows).to_csv(
        os.path.join(RUN_DIR, "results", "sample_size_composition_diagnostics.csv"),
        index=False,
    )

    manifest = {
        "seed": cfg.SEED,
        "match_model_a_to_model_b_sample_size": cfg.MATCH_MODEL_A_TO_MODEL_B_SAMPLE_SIZE,
        "match_age_bin_width": cfg.MATCH_AGE_BIN_WIDTH,
        "A_full_total_n": int(len(srcA)),
        "B_total_n": int(len(srcB)),
        "A_used_split_n": {
            "train": int(len(A_train)),
            "val": int(len(A_val)),
            "test": int(len(A_test)),
        },
        "B_split_n": {
            "train": int(len(B_train)),
            "val": int(len(B_val)),
            "test": int(len(B_test)),
        },
        "A_train_ids": A_train["ID"].astype(str).tolist(),
        "A_val_ids": A_val["ID"].astype(str).tolist(),
        "A_test_ids": A_test["ID"].astype(str).tolist(),
        "B_train_ids": B_train["ID"].astype(str).tolist(),
        "B_val_ids": B_val["ID"].astype(str).tolist(),
        "B_test_ids": B_test["ID"].astype(str).tolist(),
        "tab_winsor_q": cfg.TAB_WINSOR_Q,
        "tab_mask_prob": cfg.TAB_MASK_PROB,
        "tab_recon_weight": cfg.TAB_RECON_WEIGHT,
        "var_weight": cfg.VAR_WEIGHT,
        "tabnn_topk": cfg.TABNN_TOPK_POS,
        "tabnn_min_pos": cfg.TABNN_MIN_POS,
        "tabnn_age_gate": cfg.TABNN_AGE_GATE,
        "encoder_lr": cfg.ENCODER_LR,
        "head_lr": cfg.HEAD_LR,
        "weight_decay": cfg.WD,
        "split_test_fraction": cfg.TEST_SIZE,
        "split_val_fraction_of_trainval": cfg.VAL_SPLIT,
        "note": (
            "CNM uses the mixed healthy/phenotype-positive development population. "
            "Tabular-neighbour positives are selected by tabular-embedding similarity only."
        ),
    }
    with open(os.path.join(RUN_DIR, "results", "training_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    # Tabular preprocessing is fitted on the CNM training split only.
    tab_wins, tab_imputer, tab_scaler = fit_imputer_scaler(A_train, tab_cols)
    with open(os.path.join(RUN_DIR, "models", "tab_winsorizer.pkl"), "wb") as f:
        pickle.dump(tab_wins, f)
    with open(os.path.join(RUN_DIR, "models", "tab_imputer.pkl"), "wb") as f:
        pickle.dump(tab_imputer, f)
    with open(os.path.join(RUN_DIR, "models", "tab_scaler.pkl"), "wb") as f:
        pickle.dump(tab_scaler, f)

    # Data loaders
    mri_cache_train: Dict[str, torch.Tensor] = {}
    mri_cache_eval: Dict[str, torch.Tensor] = {}
    mri_cache_for: Dict[str, torch.Tensor] = {}
    mri_cache_ukb: Dict[str, torch.Tensor] = {}

    dsA_tr = MRI_Tab_Dataset(
        A_train, tab_cols, tab_wins, tab_imputer, tab_scaler,
        mri_cache_train, augment=cfg.AUGMENT_TRAIN,
    )
    dsA_val = MRI_Tab_Dataset(
        A_val, tab_cols, tab_wins, tab_imputer, tab_scaler,
        mri_cache_train, augment=False,
    )
    loaderA_tr = DataLoader(
        dsA_tr, batch_size=cfg.BATCH, shuffle=True,
        num_workers=cfg.NUM_WORKERS, pin_memory=True,
        persistent_workers=False, drop_last=True,
    )
    loaderA_val = DataLoader(
        dsA_val, batch_size=cfg.BATCH, shuffle=False,
        num_workers=cfg.NUM_WORKERS, pin_memory=True,
        persistent_workers=False, drop_last=True,
    )

    dsB_tr = MRIDatasetOnly(B_train, mri_cache_train, augment=cfg.AUGMENT_TRAIN)
    dsB_val = MRIDatasetOnly(B_val, mri_cache_train, augment=False)
    loaderB_tr = DataLoader(
        dsB_tr, batch_size=cfg.BATCH, shuffle=True,
        num_workers=cfg.NUM_WORKERS, pin_memory=True,
        persistent_workers=False, drop_last=True,
    )
    loaderB_val = DataLoader(
        dsB_val, batch_size=cfg.BATCH, shuffle=False,
        num_workers=cfg.NUM_WORKERS, pin_memory=True,
        persistent_workers=False, drop_last=True,
    )

    # Train CNM (Model A). Projection heads are used during training only.
    X_tmp = transform_tab(A_train.iloc[:5].copy(), tab_cols, tab_wins, tab_imputer, tab_scaler)
    tab_in_dim = X_tmp.shape[1]
    print("Model-A tab input dimension after imputation indicators:", tab_in_dim)

    mri_enc_A = ResNet3D18(cfg.MRI_LATENT, dropout_p=cfg.DROPOUT_P).to(device).float()
    tab_enc_A = TabMLP(tab_in_dim, cfg.TAB_LATENT, dropout_p=cfg.DROPOUT_P).to(device).float()
    tab_dec_A = TabDecoder(cfg.TAB_LATENT, tab_in_dim, dropout_p=cfg.DROPOUT_P).to(device).float()
    mri_proj_A = Projection(cfg.MRI_LATENT, cfg.PROJ_DIM, dropout_p=cfg.DROPOUT_P).to(device).float()
    tab_proj_A = Projection(cfg.TAB_LATENT, cfg.PROJ_DIM, dropout_p=cfg.DROPOUT_P).to(device).float()
    age_head_A = AgeHead(cfg.PROJ_DIM).to(device).float()

    print("\n" + "=" * 100)
    print("TRAIN MODEL A")
    print("=" * 100)
    train_modelA_clip(
        mri_enc_A, tab_enc_A, tab_dec_A, mri_proj_A, tab_proj_A, age_head_A,
        loaderA_tr, loaderA_val,
        epochs=cfg.MODEL_A_EPOCHS,
        encoder_lr=cfg.ENCODER_LR,
        head_lr=cfg.HEAD_LR,
        wd=cfg.WD,
    )

    torch.save(mri_enc_A.state_dict(), os.path.join(RUN_DIR, "models", "modelA_mri_enc.pth"))
    # Training-only modules are saved as well.
    torch.save(tab_enc_A.state_dict(), os.path.join(RUN_DIR, "models", "modelA_tab_enc.pth"))
    torch.save(tab_dec_A.state_dict(), os.path.join(RUN_DIR, "models", "modelA_tab_dec.pth"))
    torch.save(mri_proj_A.state_dict(), os.path.join(RUN_DIR, "models", "modelA_mri_proj_training_only.pth"))
    torch.save(tab_proj_A.state_dict(), os.path.join(RUN_DIR, "models", "modelA_tab_proj_training_only.pth"))
    torch.save(age_head_A.state_dict(), os.path.join(RUN_DIR, "models", "modelA_age_head_aux_training_only.pth"))

    # Train DNM (Model B).
    mri_enc_B = ResNet3D18(cfg.MRI_LATENT, dropout_p=cfg.DROPOUT_P).to(device).float()
    age_head_B = AgeHead(cfg.MRI_LATENT).to(device).float()

    print("\n" + "=" * 100)
    print("TRAIN MODEL B")
    print("=" * 100)
    train_modelB_mri_age(
        mri_enc_B, age_head_B,
        loaderB_tr, loaderB_val,
        epochs=cfg.MODEL_B_EPOCHS,
        encoder_lr=cfg.ENCODER_LR,
        head_lr=cfg.HEAD_LR,
        wd=cfg.WD,
    )

    torch.save(mri_enc_B.state_dict(), os.path.join(RUN_DIR, "models", "modelB_mri_enc.pth"))
    torch.save(age_head_B.state_dict(), os.path.join(RUN_DIR, "models", "modelB_age_head_aux_training_only.pth"))

    def embed_A_lat(mri_batch: torch.Tensor) -> torch.Tensor:
        mri_enc_A.eval()
        return mri_enc_A(mri_batch)

    def embed_B_lat(mri_batch: torch.Tensor) -> torch.Tensor:
        mri_enc_B.eval()
        return mri_enc_B(mri_batch)

    # Ridge age readouts for both models are fitted on the DNM training controls.
    print("\n" + "=" * 100)
    print("FIT COMMON-SAMPLE HEALTHY RIDGE AGE READOUTS")
    print("=" * 100)

    embA_probe, age_probe_A, _, ids_probe_A = extract_embeddings(
        embed_A_lat, B_train, mri_cache_eval
    )
    embB_probe, age_probe_B, _, ids_probe_B = extract_embeddings(
        embed_B_lat, B_train, mri_cache_eval
    )

    if not np.array_equal(ids_probe_A.astype(str), ids_probe_B.astype(str)):
        raise RuntimeError("Common ridge-probe A/B IDs differ.")
    if not np.allclose(age_probe_A, age_probe_B, equal_nan=True):
        raise RuntimeError("Common ridge-probe A/B ages differ.")

    ridgeA = fit_ridge_probe_on_train(embA_probe, age_probe_A)
    ridgeB = fit_ridge_probe_on_train(embB_probe, age_probe_B)

    with open(os.path.join(RUN_DIR, "models", "ridge_probe_modelA_latent.pkl"), "wb") as f:
        pickle.dump(ridgeA, f)
    with open(os.path.join(RUN_DIR, "models", "ridge_probe_modelB_latent.pkl"), "wb") as f:
        pickle.dump(ridgeB, f)

    pd.DataFrame({"ID": ids_probe_A.astype(str), "age": age_probe_A.astype(float)}).to_csv(
        os.path.join(RUN_DIR, "results", "common_ridge_probe_healthy_ids.csv"),
        index=False,
    )

    # Export latent embeddings and age predictions.
    # BAG here is uncorrected; Stage-1 confound correction is applied downstream.
    summaries = []

    # NAKO development population (not an evaluation set).
    s = _extract_pair_on_dataframe(
        "NAKO_development_all",
        df_all,
        mri_cache_eval,
        embed_A_lat, embed_B_lat,
        ridgeA, ridgeB,
    )
    if s is not None:
        summaries.append(s)

    # FOR2107
    df_for = build_for2107_dataframe()
    if df_for is not None and len(df_for) > 0:
        s = _extract_pair_on_dataframe(
            "FOR2107_all",
            df_for,
            mri_cache_for,
            embed_A_lat, embed_B_lat,
            ridgeA, ridgeB,
        )
        if s is not None:
            summaries.append(s)

    # UK Biobank
    df_ukb = build_ukb_dataframe()
    if df_ukb is not None and len(df_ukb) > 0:
        s = _extract_pair_on_dataframe(
            "UKB_all",
            df_ukb,
            mri_cache_ukb,
            embed_A_lat, embed_B_lat,
            ridgeA, ridgeB,
        )
        if s is not None:
            summaries.append(s)

    with open(os.path.join(RUN_DIR, "results", "age_BAG_summary.json"), "w") as f:
        json.dump(summaries, f, indent=2)

    print("\n" + "=" * 100)
    print("DONE")
    print("=" * 100)
    print("Output:", RUN_DIR)
    if cfg.MATCH_MODEL_A_TO_MODEL_B_SAMPLE_SIZE:
        print(
            "Sample-size sensitivity active: Model-A train/val/test N exactly equal Model-B train/val/test N."
        )
    print(
        "Downstream exported representation spaces: A_latent and B_latent only. "
        "A projection heads were used only to train CNM."
    )


if __name__ == "__main__":
    main()
