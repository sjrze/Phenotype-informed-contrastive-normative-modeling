#!/usr/bin/env python3
"""Export latent embeddings and age predictions for CNM and DNM in all cohorts.

Loads the MRI encoders and ridge age readouts from the full training run,
extracts the 1024-D latent embeddings for UK Biobank, NAKO and FOR2107, and
writes per-cohort and per-subset prediction files (predicted age, raw BAG).

Group definitions:
- UKB HEALTHY: IDs listed in the healthy-ID file
- NAKO HEALTHY / PATIENT: cohort_status column
- FOR2107 HEALTHY / PATIENT: source CSV
Diagnosis flags only define additional subsets and never change the
HEALTHY / PATIENT assignment.

Paths are read from environment variables; see paths.env.example.
"""

import os
import json
from typing import Dict, List, Any

import numpy as np
import pandas as pd
import torch
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.linear_model import Ridge

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cnm.export.config import cfg, device  # noqa: E402
from cnm.export.cohorts import build_all_datasets_and_subsets, find_existing_dir, sanitize_name  # noqa: E402
from cnm.export.embedding import ResNet3D18, extract_embeddings, load_pickle_if_exists, must_exist  # noqa: E402
from cnm.export.reporting import save_full_method_embeddings, save_one_page, save_subset_embeddings, summarize_age, summarize_bag_group  # noqa: E402

os.makedirs(cfg.OUT_DIR, exist_ok=True)
os.makedirs(os.path.join(cfg.OUT_DIR, "predictions"), exist_ok=True)
os.makedirs(os.path.join(cfg.OUT_DIR, "embeddings_full"), exist_ok=True)
os.makedirs(os.path.join(cfg.OUT_DIR, "embeddings_subsets"), exist_ok=True)
os.makedirs(os.path.join(cfg.OUT_DIR, "dataset_reports"), exist_ok=True)

MODEL_DIR = find_existing_dir(cfg.MODEL_DIR_CANDIDATES)
print("Using MODEL_DIR:", MODEL_DIR)


def method_artifacts(method: str) -> Dict[str, Any]:
    ridge_map = {
        "A_latent": "ridge_probe_modelA_latent.pkl",
        "B_latent": "ridge_probe_modelB_latent.pkl",
    }

    out: Dict[str, Any] = {}
    out["ridge_path"] = os.path.join(MODEL_DIR, ridge_map[method])
    out["ridge"] = load_pickle_if_exists(out["ridge_path"])

    out["calibrator"] = None
    out["calibrator_path"] = None
    for cand in [
        os.path.join(MODEL_DIR, f"calibrator_{method}.pkl"),
        os.path.join(MODEL_DIR, f"calibration_{method}.pkl"),
    ]:
        c = load_pickle_if_exists(cand)
        if c is not None:
            out["calibrator"] = c
            out["calibrator_path"] = cand
            break

    return out


def main():
    all_datasets, all_subsets, audit_all_df, overlap_all_df, prev_all_df, merge_audit_df = build_all_datasets_and_subsets()

    paths = {
        "A_mri_enc": os.path.join(MODEL_DIR, "modelA_mri_enc.pth"),
        "B_mri_enc": os.path.join(MODEL_DIR, "modelB_mri_enc.pth"),
    }

    print("\nMODEL WEIGHT PATHS")
    for k, p in paths.items():
        print(f"{k}: {p} | exists={os.path.exists(p)}")

    mri_enc_A = ResNet3D18(latent=1024, dropout_p=0.2).to(device).float()
    mri_enc_B = ResNet3D18(latent=1024, dropout_p=0.2).to(device).float()

    must_exist(paths["A_mri_enc"])
    must_exist(paths["B_mri_enc"])

    mri_enc_A.load_state_dict(torch.load(paths["A_mri_enc"], map_location="cpu"))
    mri_enc_B.load_state_dict(torch.load(paths["B_mri_enc"], map_location="cpu"))

    mri_enc_A.eval()
    mri_enc_B.eval()

    @torch.no_grad()
    def embed_A_lat(x):
        return mri_enc_A(x)

    @torch.no_grad()
    def embed_B_lat(x):
        return mri_enc_B(x)

    methods: Dict[str, Dict[str, Any]] = {
        "A_latent": {"embedder": embed_A_lat},
        "B_latent": {"embedder": embed_B_lat},
    }

    for m in list(methods.keys()):
        art = method_artifacts(m)
        if art["ridge"] is None:
            raise RuntimeError(f"Missing ridge probe for {m}: expected {art['ridge_path']}")
        methods[m]["ridge"] = art["ridge"]
        methods[m]["calibrator"] = art.get("calibrator", None)
        methods[m]["ridge_path"] = art.get("ridge_path", None)
        methods[m]["calibrator_path"] = art.get("calibrator_path", None)
        if methods[m]["calibrator"] is not None:
            print(f"[{m}] using calibrator: {methods[m]['calibrator_path']}")

    pdf_path = os.path.join(cfg.OUT_DIR, "MULTI_DATASET_REEVAL_ALL_METHODS.pdf")
    summary: Dict[str, Any] = {
        "model_dir": MODEL_DIR,
        "out_dir": cfg.OUT_DIR,
        "group_audit_csv": os.path.join(cfg.OUT_DIR, "dataset_reports", "ALL_DATASETS__group_audit.csv"),
        "healthy_patient_overlap_csv": os.path.join(cfg.OUT_DIR, "dataset_reports", "ALL_DATASETS__healthy_patient_overlap.csv"),
        "flag_prevalence_csv": os.path.join(cfg.OUT_DIR, "dataset_reports", "ALL_DATASETS__flag_prevalence.csv"),
        "merge_audit_csv": os.path.join(cfg.OUT_DIR, "dataset_reports", "ALL_DATASETS__merge_audit.csv"),
        "methods": {},
    }

    all_outputs: List[pd.DataFrame] = []

    subsets_by_dataset: Dict[str, Dict[str, pd.DataFrame]] = {k: {} for k in all_datasets.keys()}
    for subset_name, df_sub in all_subsets.items():
        ds_name = subset_name.split("__")[0]
        if ds_name in subsets_by_dataset:
            subsets_by_dataset[ds_name][subset_name] = df_sub

    with PdfPages(pdf_path) as pdf:
        for dataset_name, df_all in all_datasets.items():
            df_all = df_all.reset_index(drop=True).copy()
            master_ids = df_all["ID"].astype(str).to_numpy()
            id_to_index = pd.Series(np.arange(len(df_all)), index=master_ids)

            print(f"\n{'#'*90}")
            print(f"EVALUATING DATASET: {dataset_name}")
            print(f"{'#'*90}")

            for method_name, info in methods.items():
                print(f"\n=== {dataset_name} | {method_name} | extracting full embeddings ===")

                emb_all, ages_all, ids_all = extract_embeddings(info["embedder"], df_all)

                if len(ids_all) != len(df_all):
                    raise RuntimeError(f"{dataset_name} | {method_name}: extracted ID length mismatch.")
                if not np.array_equal(ids_all.astype(str), master_ids.astype(str)):
                    raise RuntimeError(f"{dataset_name} | {method_name}: extracted ID order mismatch.")

                ridge: Ridge = info["ridge"]
                age_pred_all = ridge.predict(emb_all).astype(float)

                cal = info.get("calibrator", None)
                if cal is not None:
                    try:
                        age_pred_all = cal.predict(age_pred_all.reshape(-1, 1)).astype(float).ravel()
                    except Exception:
                        age_pred_all = cal.predict(age_pred_all).astype(float)

                bag_all = (age_pred_all - ages_all).astype(float)

                full_npz = None
                full_meta = None
                if cfg.SAVE_FULL_METHOD_EMBEDDINGS:
                    full_npz, full_meta = save_full_method_embeddings(
                        dataset_name=dataset_name,
                        method_name=method_name,
                        emb=emb_all,
                        ids=ids_all,
                        ages=ages_all,
                        age_pred=age_pred_all,
                        bag=bag_all,
                        df_all=df_all,
                    )

                save_one_page(pdf, f"{dataset_name} | {method_name} | ALL", ages_all, age_pred_all)

                overall_stats = summarize_age(ages_all, age_pred_all)
                overall_stats.update({
                    "full_embeddings_npz": full_npz,
                    "full_metadata_csv": full_meta,
                    "ridge_path": info.get("ridge_path"),
                    "calibrator_path": info.get("calibrator_path"),
                    "embedding_dim": int(emb_all.shape[1]),
                })
                summary["methods"].setdefault(method_name, {})
                summary["methods"][method_name][f"{dataset_name}__ALL"] = overall_stats

                for subset_name, df_sub in subsets_by_dataset[dataset_name].items():
                    subset_ids = df_sub["ID"].astype(str).to_numpy()
                    valid_mask = np.array([sid in id_to_index.index for sid in subset_ids], dtype=bool)
                    subset_ids = subset_ids[valid_mask]
                    if len(subset_ids) == 0:
                        continue

                    idx = id_to_index.loc[subset_ids].to_numpy(dtype=int)

                    emb_sub = emb_all[idx]
                    ages_sub = ages_all[idx]
                    age_pred_sub = age_pred_all[idx]
                    bag_sub = bag_all[idx]

                    out_df = df_sub.loc[valid_mask].copy().reset_index(drop=True)
                    out_df["ID"] = subset_ids.astype(str)
                    out_df["age"] = ages_sub.astype(float)
                    out_df["age_pred"] = age_pred_sub.astype(float)
                    out_df["BAG"] = bag_sub.astype(float)
                    out_df["subset"] = subset_name
                    out_df["dataset"] = dataset_name
                    out_df["method"] = method_name
                    out_df["age_bin"] = (out_df["age"] // cfg.AGE_BIN_WIDTH).astype("Int64") * cfg.AGE_BIN_WIDTH

                    pred_fp = os.path.join(
                        cfg.OUT_DIR,
                        "predictions",
                        f"predictions_{sanitize_name(method_name)}__{sanitize_name(subset_name)}.csv"
                    )
                    out_df.to_csv(pred_fp, index=False)
                    print("Saved:", pred_fp)

                    subset_emb_fp = None
                    if cfg.SAVE_SUBSET_EMBEDDINGS:
                        subset_emb_fp = save_subset_embeddings(method_name, subset_name, emb_sub, out_df)

                    if not subset_name.endswith("__ALL"):
                        save_one_page(pdf, f"{dataset_name} | {method_name} | {subset_name}", ages_sub, age_pred_sub)

                    stats = summarize_age(ages_sub, age_pred_sub)
                    stats.update(summarize_bag_group(out_df))
                    stats["predictions_csv"] = pred_fp
                    stats["embeddings_npz"] = subset_emb_fp
                    summary["methods"][method_name][subset_name] = stats

                    all_outputs.append(out_df)

    if len(all_outputs) > 0:
        merged_df = pd.concat(all_outputs, axis=0, ignore_index=True)
        merged_pred_fp = os.path.join(cfg.OUT_DIR, "ALL_PREDICTIONS_MERGED.csv")
        merged_df.to_csv(merged_pred_fp, index=False)
        print("Saved:", merged_pred_fp)
        summary["merged_predictions_csv"] = merged_pred_fp

        rows = []
        for method_name, subdict in summary["methods"].items():
            for subset_name, st in subdict.items():
                rows.append({
                    "method": method_name,
                    "subset": subset_name,
                    "n": st.get("n"),
                    "n_valid": st.get("n_valid"),
                    "MAE": st.get("MAE"),
                    "bias": st.get("bias"),
                    "r": st.get("r"),
                    "bag_mean": st.get("bag_mean"),
                    "bag_std": st.get("bag_std"),
                })
        summary_table = pd.DataFrame(rows)
        summary_table_fp = os.path.join(cfg.OUT_DIR, "SUMMARY_TABLE.csv")
        summary_table.to_csv(summary_table_fp, index=False)
        print("Saved:", summary_table_fp)
        summary["summary_table_csv"] = summary_table_fp
    else:
        summary["merged_predictions_csv"] = None
        summary["summary_table_csv"] = None

    summary_fp = os.path.join(cfg.OUT_DIR, "MULTI_DATASET_REEVAL_SUMMARY.json")
    with open(summary_fp, "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved:", summary_fp)

    print("\nDONE.")
    print("PDF:", pdf_path)
    print("SUMMARY:", summary_fp)
    print("\nCore rule used:")
    print("- UKB HEALTHY = explicit healthy file only")
    print("- NAKO HEALTHY/PATIENT = cohort_status only")
    print("- FOR HEALTHY/PATIENT = source CSV only")
    print("- Diagnosis flags only define additional subsets")


if __name__ == "__main__":
    main()
