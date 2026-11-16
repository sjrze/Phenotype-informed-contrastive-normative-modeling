#!/usr/bin/env python3
"""Development-matched sensitivity analysis: retrain CNM on the DNM participants.

CNM is retrained from random initialization on the 12,212 strict healthy
controls used for DNM, with the same train/validation/development-test
membership (7,815 / 1,954 / 2,443), read from the manifest written by
train_cnm_dnm.py. Architecture, objective, loss weights and optimization
settings are the same as in train_cnm_dnm.py; tabular preprocessing is
refitted on the training split. DNM is not retrained.

Paths are read from environment variables; see paths.env.example.
"""

import os
import pickle
import json
from typing import Dict

import pandas as pd

import torch
from torch.utils.data import DataLoader

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cnm.config import cfg, device  # noqa: E402
from cnm.data import build_internal_dataframe  # noqa: E402
from cnm.datasets import MRI_Tab_Dataset  # noqa: E402
from cnm.models import AgeHead, Projection, ResNet3D18, TabDecoder, TabMLP  # noqa: E402
from cnm.splits import _assert_same_healthy_population, _manifest_ids, _ordered_subset_by_ids, split_diagnostics  # noqa: E402
from cnm.tabular import _drop_non_tab_column, filter_tab_cols, fit_imputer_scaler, transform_tab  # noqa: E402
from cnm.training import train_modelA_clip  # noqa: E402
from cnm.utils import set_seed  # noqa: E402

# CNM is developed on strict healthy controls only.
cfg.TRAIN_MODEL_A_WITH_PATIENTS = False

RUN_TAG = "HEALTHY_ONLY_CNM_SAME_DNM_IDS"
RUN_DIR = os.path.join(cfg.OUT_DIR, RUN_TAG)
cfg.RUN_DIR = RUN_DIR
os.makedirs(RUN_DIR, exist_ok=True)
os.makedirs(os.path.join(RUN_DIR, "models"), exist_ok=True)
os.makedirs(os.path.join(RUN_DIR, "results"), exist_ok=True)
os.makedirs(os.path.join(RUN_DIR, "results", "embeddings_npz"), exist_ok=True)

set_seed(cfg.SEED, cfg.DETERMINISTIC)


def main():
    print("\n" + "=" * 100)
    print("HEALTHY-ONLY CNM ON THE DNM PARTICIPANTS AND SPLITS")
    print("Only CNM is trained; DNM is reused from the full run.")
    print("=" * 100)
    print("RUN_DIR:", RUN_DIR)

    # Build the NAKO development dataframe.
    df_all = build_internal_dataframe()

    add_path = os.environ.get("NAKO_TABULAR_CSV", "<NAKO_TABULAR_CSV>")
    add = pd.read_csv(add_path)
    df_all["ID"] = df_all["ID"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    add["ID"] = add["ID"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    df_all = df_all.merge(add, on="ID", how="left", suffixes=("", "_add"))
    print(f"Internal dataset size after covariate/tabular merge: {len(df_all)}")

    # Tabular inputs exclude identifiers, age, sex, site,
    # diagnosis/case labels and TIV.
    exact_non_tab = {
        "ID", "file_path", "diag", "diagnosis", "age", "age_bin", "label",
        "case_dep", "case_anx", "case_alc", "case_strk", "case_any",
        "sex", "site",
        "TIV", "eTIV", "eTIV_calculated",
    }
    tab_cols_all = [c for c in df_all.columns if not _drop_non_tab_column(c, exact_non_tab)]
    tab_cols = filter_tab_cols(tab_cols_all)
    if len(tab_cols) == 0:
        raise RuntimeError("No tabular columns remain for healthy-only CNM.")

    print(f"Final candidate CNM tabular columns: {len(tab_cols)}")
    pd.Series(tab_cols, name="tabular_feature").to_csv(
        os.path.join(RUN_DIR, "results", "modelA_tabular_columns.csv"), index=False
    )
    if len(tab_cols) != 125:
        print(
            "WARNING: expected 125 tabular columns, found", len(tab_cols),
            ". Check results/modelA_tabular_columns.csv."
        )

    # Reuse the DNM participant IDs and splits from the full-run manifest.
    full_manifest_path = os.path.join(cfg.OUT_DIR, "FULL_A_vs_B_LATENT", "results", "training_manifest.json")
    if not os.path.exists(full_manifest_path):
        raise FileNotFoundError(
            f"Existing full-run training manifest not found: {full_manifest_path}\n"
            "Run train_cnm_dnm.py first; this script reuses its DNM split."
        )

    with open(full_manifest_path, "r") as f:
        full_manifest = json.load(f)

    train_ids = _manifest_ids(full_manifest, ["control_train_ids", "B_train_ids", "modelB_train_ids"], "DNM train")
    val_ids   = _manifest_ids(full_manifest, ["control_val_ids", "B_val_ids", "modelB_val_ids"], "DNM validation")
    test_ids  = _manifest_ids(full_manifest, ["control_test_ids", "B_test_ids", "modelB_test_ids"], "DNM development-test")

    A_train = _ordered_subset_by_ids(df_all, train_ids, "healthy-only CNM train")
    A_val   = _ordered_subset_by_ids(df_all, val_ids,   "healthy-only CNM validation")
    A_test  = _ordered_subset_by_ids(df_all, test_ids,  "healthy-only CNM development-test")

    _assert_same_healthy_population(A_train, A_val, A_test)

    print("\nDNM-matched healthy splits")
    print(f"train={len(A_train)} | val={len(A_val)} | test={len(A_test)} | total={len(A_train)+len(A_val)+len(A_test)}")
    print("diag positives:", int(pd.to_numeric(pd.concat([A_train,A_val,A_test])["diag"], errors="coerce").sum()))
    print("case_any positives:", int(pd.to_numeric(pd.concat([A_train,A_val,A_test])["case_any"], errors="coerce").sum()))

    # Save a split audit before training.
    audit = pd.DataFrame([
        split_diagnostics("healthy_CNM_train_same_as_DNM", A_train),
        split_diagnostics("healthy_CNM_val_same_as_DNM", A_val),
        split_diagnostics("healthy_CNM_test_same_as_DNM", A_test),
    ])
    audit.to_csv(os.path.join(RUN_DIR, "results", "healthy_only_split_audit.csv"), index=False)

    manifest = {
        "design": "Healthy-only CNM trained on the DNM strict-healthy participant IDs and train/validation/development-test split.",
        "source_manifest": full_manifest_path,
        "source_additional_tabular_file": add_path,
        "train_n": len(A_train),
        "val_n": len(A_val),
        "test_n": len(A_test),
        "total_n": len(A_train) + len(A_val) + len(A_test),
        "train_ids": A_train["ID"].astype(str).tolist(),
        "val_ids": A_val["ID"].astype(str).tolist(),
        "test_ids": A_test["ID"].astype(str).tolist(),
        "tabular_n": len(tab_cols),
        "tabular_columns_csv": os.path.join(RUN_DIR, "results", "modelA_tabular_columns.csv"),
        "objective": {
            "tabular_neighbour_contrastive": 1.0,
            "participant_paired_contrastive": cfg.CLIP_STD_WEIGHT,
            "auxiliary_age_mse": cfg.AGE_WEIGHT_PHASE1,
            "masked_tabular_reconstruction": cfg.TAB_RECON_WEIGHT,
            "variance_regularization": cfg.VAR_WEIGHT,
        },
        "topk": cfg.TABNN_TOPK_POS,
        "min_positives": cfg.TABNN_MIN_POS,
        "similarity_weighted": cfg.TABNN_SIM_WEIGHTED,
        "age_gate": cfg.TABNN_AGE_GATE,
        "temperature": cfg.TEMPERATURE,
        "batch_size": cfg.BATCH,
        "encoder_lr": cfg.ENCODER_LR,
        "head_lr": cfg.HEAD_LR,
        "weight_decay": cfg.WD,
        "epochs_max": cfg.MODEL_A_EPOCHS,
        "warmup_epochs": cfg.WARMUP_EPOCHS,
        "early_stop_patience": cfg.EARLY_STOP_PATIENCE,
        "dropout": cfg.DROPOUT_P,
        "gradient_clip": cfg.GRAD_CLIP_NORM,
        "amp": cfg.USE_AMP,
        "note": "Objective and hyperparameters as in train_cnm_dnm.py; the development population is the DNM strict-healthy sample."
    }
    with open(os.path.join(RUN_DIR, "results", "healthy_only_training_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    # Tabular preprocessing is fitted on the training split only.
    tab_wins, tab_imputer, tab_scaler = fit_imputer_scaler(A_train, tab_cols)
    with open(os.path.join(RUN_DIR, "models", "tab_winsorizer.pkl"), "wb") as f:
        pickle.dump(tab_wins, f)
    with open(os.path.join(RUN_DIR, "models", "tab_imputer.pkl"), "wb") as f:
        pickle.dump(tab_imputer, f)
    with open(os.path.join(RUN_DIR, "models", "tab_scaler.pkl"), "wb") as f:
        pickle.dump(tab_scaler, f)

    # Data loaders (only CNM is trained here).
    mri_cache_train: Dict[str, torch.Tensor] = {}
    dsA_tr = MRI_Tab_Dataset(A_train, tab_cols, tab_wins, tab_imputer, tab_scaler,
                             mri_cache_train, augment=cfg.AUGMENT_TRAIN)
    dsA_val = MRI_Tab_Dataset(A_val, tab_cols, tab_wins, tab_imputer, tab_scaler,
                              mri_cache_train, augment=False)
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

    X_tmp = transform_tab(A_train.iloc[:5].copy(), tab_cols, tab_wins, tab_imputer, tab_scaler)
    tab_in_dim = X_tmp.shape[1]
    print("CNM tab input dimension after imputation indicators:", tab_in_dim)

    mri_enc_A = ResNet3D18(cfg.MRI_LATENT, dropout_p=cfg.DROPOUT_P).to(device).float()
    tab_enc_A = TabMLP(tab_in_dim, cfg.TAB_LATENT, dropout_p=cfg.DROPOUT_P).to(device).float()
    tab_dec_A = TabDecoder(cfg.TAB_LATENT, tab_in_dim, dropout_p=cfg.DROPOUT_P).to(device).float()
    mri_proj_A = Projection(cfg.MRI_LATENT, cfg.PROJ_DIM, dropout_p=cfg.DROPOUT_P).to(device).float()
    tab_proj_A = Projection(cfg.TAB_LATENT, cfg.PROJ_DIM, dropout_p=cfg.DROPOUT_P).to(device).float()
    age_head_A = AgeHead(cfg.PROJ_DIM).to(device).float()

    print("\n" + "=" * 100)
    print("TRAIN HEALTHY-ONLY CNM")
    print("DNM participants: 7,815 train / 1,954 val / 2,443 development-test")
    print(f"CNM settings: batch={cfg.BATCH}, encoder_lr={cfg.ENCODER_LR}, head_lr={cfg.HEAD_LR}, "
          f"topk={cfg.TABNN_TOPK_POS}, min_pos={cfg.TABNN_MIN_POS}, age_gate={cfg.TABNN_AGE_GATE}")
    print("=" * 100)

    train_modelA_clip(
        mri_enc_A, tab_enc_A, tab_dec_A, mri_proj_A, tab_proj_A, age_head_A,
        loaderA_tr, loaderA_val,
        epochs=cfg.MODEL_A_EPOCHS,
        encoder_lr=cfg.ENCODER_LR,
        head_lr=cfg.HEAD_LR,
        wd=cfg.WD,
    )

    # Save all components; downstream analyses use the MRI encoder latent only.
    torch.save(mri_enc_A.state_dict(), os.path.join(RUN_DIR, "models", "modelA_mri_enc_HEALTHY_ONLY.pth"))
    torch.save(tab_enc_A.state_dict(), os.path.join(RUN_DIR, "models", "modelA_tab_enc_HEALTHY_ONLY.pth"))
    torch.save(tab_dec_A.state_dict(), os.path.join(RUN_DIR, "models", "modelA_tab_dec_HEALTHY_ONLY.pth"))
    torch.save(mri_proj_A.state_dict(), os.path.join(RUN_DIR, "models", "modelA_mri_proj_HEALTHY_ONLY_training_only.pth"))
    torch.save(tab_proj_A.state_dict(), os.path.join(RUN_DIR, "models", "modelA_tab_proj_HEALTHY_ONLY_training_only.pth"))
    torch.save(age_head_A.state_dict(), os.path.join(RUN_DIR, "models", "modelA_age_head_HEALTHY_ONLY_training_only.pth"))

    print("\n" + "=" * 100)
    print("DONE — HEALTHY-ONLY CNM")
    print("=" * 100)
    print("Weights:", os.path.join(RUN_DIR, "models", "modelA_mri_enc_HEALTHY_ONLY.pth"))
    print("Manifest:", os.path.join(RUN_DIR, "results", "healthy_only_training_manifest.json"))
    print("Next step: run the same frozen UKB/NAKO/FOR validation with this encoder and refit its healthy ridge age readout.")


if __name__ == "__main__":
    main()
