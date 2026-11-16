#!/usr/bin/env python3
"""Export latent embeddings and age predictions for the healthy-only CNM.

Same cohorts and group definitions as export_predictions.py. The healthy-only
CNM gets its own ridge age readout, fitted on the 7,815 DNM training controls,
because retraining changes the latent coordinates. DNM uses its existing
encoder and ridge readout from the full run.

Paths are read from environment variables; see paths.env.example.
"""

import os
import json
import pickle
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import torch
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.linear_model import Ridge

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cnm.export.config import cfg, device  # noqa: E402
from cnm.export.cohorts import build_all_datasets_and_subsets, extract_mri_df, find_existing_dir, get_id_series, normalize_id_series, safe_read_csv, sanitize_name  # noqa: E402
from cnm.export.embedding import ResNet3D18, extract_embeddings, load_pickle_if_exists, must_exist  # noqa: E402
from cnm.export.reporting import save_full_method_embeddings, save_one_page, save_subset_embeddings, summarize_age, summarize_bag_group  # noqa: E402

cfg.OUT_DIR = os.path.join(os.environ.get("CNM_RUN_DIR", "<CNM_RUN_DIR>"), "predictions_healthy_only")
os.makedirs(cfg.OUT_DIR, exist_ok=True)
os.makedirs(os.path.join(cfg.OUT_DIR, "predictions"), exist_ok=True)
os.makedirs(os.path.join(cfg.OUT_DIR, "embeddings_full"), exist_ok=True)
os.makedirs(os.path.join(cfg.OUT_DIR, "embeddings_subsets"), exist_ok=True)
os.makedirs(os.path.join(cfg.OUT_DIR, "dataset_reports"), exist_ok=True)

MODEL_DIR = find_existing_dir(cfg.MODEL_DIR_CANDIDATES)
print("Using DNM MODEL_DIR:", MODEL_DIR)


def find_healthy_root(candidates: Tuple[str, ...]) -> str:
    required = os.path.join("models", "modelA_mri_enc_HEALTHY_ONLY.pth")
    checked = []

    for p in candidates:
        p = os.path.abspath(os.path.expanduser(p))
        checked.append(p)
        if os.path.isfile(os.path.join(p, required)):
            return p

    raise RuntimeError(
        "Could not find the HEALTHY-ONLY CNM run. Expected "
        "models/modelA_mri_enc_HEALTHY_ONLY.pth under one of:\n  - "
        + "\n  - ".join(checked)
    )


HEALTHY_ROOT = find_healthy_root(cfg.HEALTHY_ROOT_CANDIDATES)
print("Using HEALTHY-ONLY CNM ROOT:", HEALTHY_ROOT)


def method_artifacts(method: str) -> Dict[str, Any]:
    # The DNM encoder and ridge readout are reused from the full run;
    # the healthy-only CNM gets its own ridge readout.
    if method != "B_latent":
        raise ValueError(f"Existing artifact lookup is only valid for B_latent, got: {method}")

    out: Dict[str, Any] = {}
    out["ridge_path"] = os.path.join(MODEL_DIR, "ridge_probe_modelB_latent.pkl")
    out["ridge"] = load_pickle_if_exists(out["ridge_path"])

    out["calibrator"] = None
    out["calibrator_path"] = None
    for cand in [
        os.path.join(MODEL_DIR, "calibrator_B_latent.pkl"),
        os.path.join(MODEL_DIR, "calibration_B_latent.pkl"),
    ]:
        c = load_pickle_if_exists(cand)
        if c is not None:
            out["calibrator"] = c
            out["calibrator_path"] = cand
            break

    return out


def _ensure_age_column(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "age" in out.columns:
        out["age"] = pd.to_numeric(out["age"], errors="coerce")
        return out
    if "basis_age" in out.columns:
        out["age"] = pd.to_numeric(out["basis_age"], errors="coerce")
        return out
    if "label" in out.columns:
        out["age"] = pd.to_numeric(out["label"], errors="coerce")
        return out
    raise KeyError("Could not identify age column in NAKO healthy training CSV.")


def build_exact_healthy_ridge_train_df(train_ids: List[str]) -> pd.DataFrame:
    """Rebuild the ridge training set (the DNM training IDs) from the NAKO healthy label table and MRI directory."""
    healthy = safe_read_csv(cfg.NAKO_TRAIN_HEALTHY_CSV)
    healthy["ID"] = get_id_series(healthy, "ID")
    healthy = _ensure_age_column(healthy)

    if healthy["ID"].duplicated().any():
        dup = healthy.loc[healthy["ID"].duplicated(), "ID"].astype(str).head(10).tolist()
        raise RuntimeError(f"Duplicate IDs in NAKO healthy training CSV. Examples: {dup}")

    mri_df = extract_mri_df(
        "NAKO_RIDGE_TRAIN",
        cfg.NAKO_MRI_DIR,
        cfg.NAKO_MRI_PATTERN,
        cfg.NAKO_ID_REGEX,
    )

    base = healthy[["ID", "age"]].merge(mri_df, on="ID", how="inner")
    if base["ID"].duplicated().any():
        raise RuntimeError("Duplicate IDs after healthy-label/MRI merge for Ridge training.")

    base = base.set_index("ID", drop=False)
    missing = [sid for sid in train_ids if sid not in base.index]
    if missing:
        raise RuntimeError(
            f"Missing {len(missing)} healthy training IDs when rebuilding the ridge training set. "
            f"Examples: {missing[:10]}"
        )

    out = base.loc[train_ids, ["ID", "age", "file_path"]].reset_index(drop=True)
    if out["ID"].astype(str).tolist() != train_ids:
        raise RuntimeError("Ridge training ID order was not preserved.")
    if out["age"].isna().any():
        bad = out.loc[out["age"].isna(), "ID"].astype(str).head(10).tolist()
        raise RuntimeError(f"Missing age for ridge training IDs. Examples: {bad}")
    return out


def fit_healthy_a_ridge(embedder) -> Tuple[Ridge, str, Dict[str, Any]]:
    """Fit the ridge age readout for the healthy-only CNM on the 7,815 DNM training controls."""
    manifest_fp = os.path.join(HEALTHY_ROOT, "results", "healthy_only_training_manifest.json")
    must_exist(manifest_fp)

    with open(manifest_fp, "r") as f:
        manifest = json.load(f)

    train_ids = manifest.get("train_ids")
    val_ids = manifest.get("val_ids")
    test_ids = manifest.get("test_ids")
    if train_ids is None or val_ids is None or test_ids is None:
        raise KeyError(f"{manifest_fp} must contain train_ids, val_ids and test_ids")

    train_ids = normalize_id_series(pd.Series(train_ids, dtype=str)).tolist()
    val_ids = normalize_id_series(pd.Series(val_ids, dtype=str)).tolist()
    test_ids = normalize_id_series(pd.Series(test_ids, dtype=str)).tolist()

    if (len(train_ids), len(val_ids), len(test_ids)) != (7815, 1954, 2443):
        raise RuntimeError(
            "Healthy-only manifest split counts do not match DNM: "
            f"{len(train_ids)}/{len(val_ids)}/{len(test_ids)}"
        )
    all_ids = train_ids + val_ids + test_ids
    if len(set(all_ids)) != 12212:
        raise RuntimeError(
            f"Healthy-only manifest must contain 12,212 unique development IDs; "
            f"found {len(set(all_ids))}."
        )

    # If the full-run manifest is available, check that the training IDs are identical.
    source_manifest_fp = manifest.get("source_manifest")
    source_train_match = None
    if source_manifest_fp and os.path.exists(source_manifest_fp):
        with open(source_manifest_fp, "r") as f:
            source_manifest = json.load(f)
        src_train = None
        for key in ("control_train_ids", "B_train_ids", "modelB_train_ids"):
            if key in source_manifest:
                src_train = normalize_id_series(pd.Series(source_manifest[key], dtype=str)).tolist()
                break
        if src_train is not None:
            source_train_match = (src_train == train_ids)
            if not source_train_match:
                raise RuntimeError(
                    "HEALTHY-only CNM train IDs are NOT identical/order-identical to "
                    "the existing DNM train IDs in source_manifest."
                )

    # Cache the training embeddings.
    cache_fp = os.path.join(cfg.OUT_DIR, "HEALTHY_ONLY_A_RIDGE_TRAIN_EMBEDDINGS.npz")
    X = y = ids = None
    if os.path.exists(cache_fp):
        z = np.load(cache_fp, allow_pickle=True)
        required = {"embeddings", "ids", "age"}
        if required.issubset(set(z.files)):
            ids0 = normalize_id_series(pd.Series(np.asarray(z["ids"]).reshape(-1))).tolist()
            if ids0 == train_ids:
                X = np.asarray(z["embeddings"], dtype=np.float32)
                y = pd.to_numeric(
                    pd.Series(np.asarray(z["age"]).reshape(-1)),
                    errors="coerce"
                ).to_numpy(dtype=float)
                ids = ids0
                print("Reusing cached HEALTHY-only Ridge-training embeddings:", cache_fp)

    if X is None:
        train_df = build_exact_healthy_ridge_train_df(train_ids)
        X, y, ids_arr = extract_embeddings(embedder, train_df)
        ids = normalize_id_series(pd.Series(ids_arr)).tolist()
        if ids != train_ids:
            raise RuntimeError("Extracted Ridge-training ID order differs from manifest train_ids.")
        np.savez_compressed(
            cache_fp,
            embeddings=np.asarray(X, dtype=np.float32),
            ids=np.asarray(ids, dtype=str),
            age=np.asarray(y, dtype=np.float32),
        )
        print("Saved HEALTHY-only Ridge-training embedding cache:", cache_fp)

    if X.ndim != 2 or X.shape[0] != 7815 or X.shape[1] != 1024:
        raise RuntimeError(f"Unexpected Ridge training embedding shape: {X.shape}")

    finite = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    if int(finite.sum()) != 7815:
        raise RuntimeError(
            f"Non-finite healthy-A Ridge training rows: valid={int(finite.sum())}/7815"
        )

    ridge = Ridge(alpha=cfg.RIDGE_ALPHA)
    ridge.fit(X[finite], y[finite])

    ridge_fp = os.path.join(cfg.OUT_DIR, "ridge_probe_modelA_latent_HEALTHY_ONLY.pkl")
    with open(ridge_fp, "wb") as f:
        pickle.dump(ridge, f)

    audit = {
        "healthy_only_manifest": manifest_fp,
        "source_dnm_manifest": source_manifest_fp,
        "source_train_ids_exact_order_match": source_train_match,
        "ridge_alpha": cfg.RIDGE_ALPHA,
        "ridge_train_n": int(finite.sum()),
        "ridge_train_embedding_dim": int(X.shape[1]),
        "ridge_train_id_source": "healthy_only_training_manifest.train_ids",
        "ridge_training_population": "7,815 strict-healthy DNM training IDs",
        "embedding_cache": cache_fp,
    }
    audit_fp = os.path.join(cfg.OUT_DIR, "HEALTHY_ONLY_A_RIDGE_AUDIT.json")
    with open(audit_fp, "w") as f:
        json.dump(audit, f, indent=2)

    print("Fitted healthy-only CNM ridge readout:", ridge_fp)
    print("HEALTHY-only A Ridge train n:", int(finite.sum()), "| dim:", int(X.shape[1]))
    return ridge, ridge_fp, audit


def main():
    all_datasets, all_subsets, audit_all_df, overlap_all_df, prev_all_df, merge_audit_df = build_all_datasets_and_subsets()

    paths = {
        # Healthy-only CNM encoder
        "A_mri_enc_healthy_only": os.path.join(HEALTHY_ROOT, "models", "modelA_mri_enc_HEALTHY_ONLY.pth"),
        # DNM encoder from the full run
        "B_mri_enc": os.path.join(MODEL_DIR, "modelB_mri_enc.pth"),
    }

    print("\nMODEL WEIGHT PATHS")
    for k, p in paths.items():
        print(f"{k}: {p} | exists={os.path.exists(p)}")
        must_exist(p)

    mri_enc_A = ResNet3D18(latent=1024, dropout_p=0.2).to(device).float()
    mri_enc_B = ResNet3D18(latent=1024, dropout_p=0.2).to(device).float()

    mri_enc_A.load_state_dict(torch.load(paths["A_mri_enc_healthy_only"], map_location="cpu"), strict=True)
    mri_enc_B.load_state_dict(torch.load(paths["B_mri_enc"], map_location="cpu"), strict=True)
    mri_enc_A.eval()
    mri_enc_B.eval()

    @torch.no_grad()
    def embed_A_lat_healthy_only(x):
        return mri_enc_A(x)

    @torch.no_grad()
    def embed_B_lat(x):
        return mri_enc_B(x)

    # Ridge readout for the healthy-only CNM, fitted on the DNM training IDs.
    ridge_A_healthy, ridge_A_healthy_path, ridge_A_audit = fit_healthy_a_ridge(embed_A_lat_healthy_only)

    # DNM uses its existing encoder and ridge readout.
    b_art = method_artifacts("B_latent")
    if b_art["ridge"] is None:
        raise RuntimeError(f"Missing existing B Ridge probe: expected {b_art['ridge_path']}")

    methods: Dict[str, Dict[str, Any]] = {
        "A_latent_healthy_only": {
            "embedder": embed_A_lat_healthy_only,
            "ridge": ridge_A_healthy,
            "calibrator": None,
            "ridge_path": ridge_A_healthy_path,
            "calibrator_path": None,
        },
        "B_latent": {
            "embedder": embed_B_lat,
            "ridge": b_art["ridge"],
            "calibrator": b_art.get("calibrator", None),
            "ridge_path": b_art.get("ridge_path"),
            "calibrator_path": b_art.get("calibrator_path"),
        },
    }
    if methods["B_latent"]["calibrator"] is not None:
        print(f"[B_latent] using existing calibrator: {methods['B_latent']['calibrator_path']}")

    pdf_path = os.path.join(cfg.OUT_DIR, "MULTI_DATASET_REEVAL_HEALTHY_ONLY_CNM_VS_DNM.pdf")
    summary: Dict[str, Any] = {
        "existing_dnm_model_dir": MODEL_DIR,
        "healthy_only_cnm_root": HEALTHY_ROOT,
        "healthy_only_a_ridge_audit": ridge_A_audit,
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
    print("\nModel rule used:")
    print("- CNM = healthy-only A_latent encoder (12,212 strict-healthy DNM IDs)")
    print("- CNM ridge = fitted on the 7,815 DNM training IDs")
    print("- DNM = B_latent encoder and ridge readout from the full run")
    print("\nCore group rule used:")
    print("- UKB HEALTHY = explicit healthy file only")
    print("- NAKO HEALTHY/PATIENT = cohort_status only")
    print("- FOR HEALTHY/PATIENT = source CSV only")
    print("- Diagnosis flags only define additional subsets")


if __name__ == "__main__":
    main()
