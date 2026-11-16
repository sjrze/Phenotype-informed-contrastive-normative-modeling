#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PCA and directional analysis of the frozen CNM and DNM latent embeddings (20 PCs).

- PCA (mean-centred covariance, 20 components) is fitted separately for CNM
  (A_latent) and DNM (B_latent) on the same NAKO development-training controls.
  Evaluation participants (UKB, held-out NAKO, FOR2107) never enter the fit.
- PC scores are adjusted for nuisance covariates with coefficients fitted in the
  frozen healthy reference only, then standardized to that reference.
- For each cohort and threshold contrast, the case-minus-reference direction in
  the 20-PC space is tested by label permutation (norm of the mean difference),
  with bootstrap direction stability; BH-FDR across the nine contrasts per model.
- Tested directions are mapped back to latent space for anatomical mapping.

Inputs are listed in a JSON file (CNM_DIRECTIONAL_INPUTS; see
inputs.example.json). Outputs go to $CNM_DIRECTIONAL_DIR/source_results and
include participant-level PC coordinates: keep them private.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import hashlib
import shutil
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# Configuration
# Input paths are read from a JSON file (see inputs.example.json):
#   final_manifest_csv, dev_split_manifest_csv,
#   dev_train_files: {stage: [npz, ...]}, eval_files: {stage: {cohort: [npz, ...]}}
_INPUTS_JSON = Path(os.environ.get("CNM_DIRECTIONAL_INPUTS", "<CNM_DIRECTIONAL_INPUTS>"))
with open(_INPUTS_JSON, "r", encoding="utf-8") as _fh:
    _inputs = json.load(_fh)

FINAL_MANIFEST_CSV = _inputs["final_manifest_csv"]
DEV_SPLIT_MANIFEST_CSV = _inputs["dev_split_manifest_csv"]
DEV_TRAIN_FILES = _inputs["dev_train_files"]
EVAL_FILES = _inputs["eval_files"]

STAGES = ["A_latent", "B_latent"]
COHORTS = ["UKB", "NAKO", "FOR2107"]
INSTRUMENT_KEYS = ["PHQ9", "GAD7", "AUDIT"]

# One prespecified PCA only: mean-centered covariance PCA on the real latent
# embeddings. Exactly the first 20 PCs are fitted, tested, validated and mapped.
PCA_MODE = "centered"
N_PCS = 20
MAX_PCS = N_PCS
PRIMARY_PC_TESTS = N_PCS
RANDOM_SEED = 20260804
RIDGE_ALPHA = 1.0

# Defaults are final-run values. CLI options can temporarily override these for
# a quick pilot without editing the script.
N_BOOTSTRAP = 10_000
N_PERMUTATION = 10_000
OUT_DIR = Path(os.environ.get("CNM_DIRECTIONAL_DIR", "<CNM_DIRECTIONAL_DIR>")) / "source_results"

INSTRUMENT_META = {
    ("UKB", "PHQ9"): {"instrument_label": "PHQ-9", "threshold_label": ">=10"},
    ("UKB", "GAD7"): {"instrument_label": "GAD-7", "threshold_label": ">=10"},
    ("UKB", "AUDIT"): {"instrument_label": "AUDIT", "threshold_label": ">=8"},
    ("NAKO", "PHQ9"): {"instrument_label": "PHQ-9", "threshold_label": ">=10"},
    ("NAKO", "GAD7"): {"instrument_label": "GAD-7", "threshold_label": ">=10"},
    ("NAKO", "AUDIT"): {"instrument_label": "AUDIT-C", "threshold_label": ">=8"},
    ("FOR2107", "PHQ9"): {"instrument_label": "BDI-II", "threshold_label": ">=14"},
    ("FOR2107", "GAD7"): {"instrument_label": "STAI-S", "threshold_label": ">=40"},
    ("FOR2107", "AUDIT"): {"instrument_label": "AUDIT", "threshold_label": ">=8"},
}

# BASIC UTILITIES


def normalize_id(values: Iterable[object]) -> pd.Series:
    return (
        pd.Series(values, dtype="object")
        .astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )


def bool_series(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def instrument_metadata(cohort: str, instrument_key: str) -> Dict[str, str]:
    try:
        return INSTRUMENT_META[(cohort, instrument_key)]
    except KeyError as exc:
        raise KeyError(f"Missing instrument metadata for {cohort}/{instrument_key}") from exc


def bh_fdr(pvalues: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    out = np.full(len(p), np.nan)
    valid = np.isfinite(p)
    if not valid.any():
        return out
    pv = p[valid]
    order = np.argsort(pv)
    ranked = pv[order]
    q = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    tmp = np.empty_like(q)
    tmp[order] = q
    out[valid] = tmp
    return out


def hedges_g(case: np.ndarray, ref: np.ndarray) -> float:
    case = np.asarray(case, float)
    ref = np.asarray(ref, float)
    case = case[np.isfinite(case)]
    ref = ref[np.isfinite(ref)]
    if len(case) < 2 or len(ref) < 2:
        return np.nan
    pooled = np.sqrt(
        ((len(case) - 1) * np.var(case, ddof=1) +
         (len(ref) - 1) * np.var(ref, ddof=1)) /
        (len(case) + len(ref) - 2)
    )
    if pooled <= 0:
        return np.nan
    d = (np.mean(case) - np.mean(ref)) / pooled
    df = len(case) + len(ref) - 2
    correction = 1 - 3 / (4 * df - 1)
    return float(correction * d)


def permutation_mean_difference(
    case: np.ndarray,
    ref: np.ndarray,
    n_perm: int,
    seed: int,
) -> float:
    case = np.asarray(case, float)
    ref = np.asarray(ref, float)
    observed = abs(np.mean(case) - np.mean(ref))
    pool = np.concatenate([case, ref])
    n_case = len(case)
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(n_perm):
        idx = rng.permutation(len(pool))
        diff = abs(np.mean(pool[idx[:n_case]]) - np.mean(pool[idx[n_case:]]))
        exceed += diff >= observed - 1e-15
    return (exceed + 1) / (n_perm + 1)


def bootstrap_g_ci(
    case: np.ndarray,
    ref: np.ndarray,
    n_boot: int,
    seed: int,
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    values = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        values[index] = hedges_g(
            case[rng.integers(0, len(case), len(case))],
            ref[rng.integers(0, len(ref), len(ref))],
        )
    return tuple(np.nanpercentile(values, [2.5, 97.5]))


# EMBEDDING LOADING

EMBED_KEYS = ["embeddings", "emb", "embed", "features", "latent", "z", "arr_0"]
ID_KEYS = ["ID", "id", "ids", "eid", "subject_id", "participant_id"]


def load_npz(path: str) -> Tuple[np.ndarray, np.ndarray]:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    data = np.load(path, allow_pickle=True)
    embedding_key = next((key for key in EMBED_KEYS if key in data), None)
    if embedding_key is None:
        # Only accept the first array when the file has one array, to avoid
        # selecting the wrong object from multi-array NPZ files.
        keys = list(data.keys())
        if len(keys) != 1:
            raise KeyError(f"No known embedding key in {path}; keys={keys}")
        embedding_key = keys[0]
    id_key = next((key for key in ID_KEYS if key in data), None)
    if id_key is None:
        raise KeyError(f"No ID array in {path}; do not infer row order")

    embeddings = np.asarray(data[embedding_key], dtype=np.float32)
    ids = normalize_id(np.asarray(data[id_key]).ravel()).to_numpy()
    if embeddings.ndim != 2:
        raise ValueError(f"Expected 2-D embeddings in {path}, got {embeddings.shape}")
    if len(ids) != len(embeddings):
        raise ValueError(f"ID/embedding length mismatch in {path}")
    if not np.isfinite(embeddings).all():
        raise ValueError(f"Non-finite embeddings in {path}")
    return embeddings, ids


def load_embedding_files(paths: Sequence[str], label: str) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    dimension: int | None = None
    for path in paths:
        embeddings, ids = load_npz(path)
        if dimension is None:
            dimension = embeddings.shape[1]
        elif embeddings.shape[1] != dimension:
            raise ValueError(f"Embedding dimension mismatch in {label}: {path}")
        frame = pd.DataFrame({"ID": ids})
        frame["embedding_row"] = list(embeddings)
        frame["source_file"] = path
        frames.append(frame)

    merged = pd.concat(frames, ignore_index=True)
    duplicates = merged[merged.duplicated("ID", keep=False)].sort_values("ID")
    if not duplicates.empty:
        # Duplicate IDs across files are rejected: older HEALTHY/PATIENT
        # partitions may no longer agree with the final manifest.
        raise ValueError(
            f"{label}: {duplicates['ID'].nunique()} duplicate IDs across embedding files"
        )
    return merged


def embedding_matrix(frame: pd.DataFrame, ordered_ids: Sequence[str]) -> np.ndarray:
    indexed = frame.set_index("ID")
    missing = [sid for sid in ordered_ids if sid not in indexed.index]
    if missing:
        raise ValueError(f"Missing {len(missing)} requested embeddings; first={missing[:5]}")
    return np.vstack(indexed.loc[list(ordered_ids), "embedding_row"].to_numpy())


# PCA FITTING ON COMMON TRAINING HEALTHY IDS

@dataclass
class FittedPCA:
    stage: str
    fit_ids: List[str]
    scaler: StandardScaler
    pca: PCA
    pca_mode: str = "standardized"

    def latent_scale(self) -> np.ndarray:
        if self.scaler.scale_ is None:
            return np.ones(self.pca.components_.shape[1], dtype=float)
        return np.asarray(self.scaler.scale_, dtype=float)


def anchor_pc_signs(pca: PCA) -> None:
    """Resolve arbitrary PC signs reproducibly using the largest loading."""
    for pc in range(pca.components_.shape[0]):
        loading = pca.components_[pc]
        anchor = int(np.argmax(np.abs(loading)))
        if loading[anchor] < 0:
            pca.components_[pc] *= -1


def prepare_fit_ids(
    split_manifest: pd.DataFrame,
    train_frames: Mapping[str, pd.DataFrame],
    evaluation_manifest: pd.DataFrame,
) -> List[str]:
    required = {"cohort", "ID", "split", "healthy_for_common_pca"}
    missing_columns = required - set(split_manifest.columns)
    if missing_columns:
        raise ValueError(f"Development split manifest missing columns: {missing_columns}")

    split_manifest = split_manifest.copy()
    split_manifest["ID"] = normalize_id(split_manifest["ID"])
    split_manifest = split_manifest[split_manifest["cohort"].astype(str).str.upper().eq("NAKO")].copy()
    split_manifest["healthy_for_common_pca"] = bool_series(
        split_manifest["healthy_for_common_pca"]
    )
    eligible = set(
        split_manifest.loc[
            split_manifest["split"].astype(str).str.lower().eq("train")
            & split_manifest["healthy_for_common_pca"],
            "ID",
        ]
    )
    common = eligible.copy()
    for stage in STAGES:
        common &= set(train_frames[stage]["ID"])
    evaluation_ids = set(evaluation_manifest.loc[evaluation_manifest["cohort"].eq("NAKO"), "ID"])
    overlap = common & evaluation_ids
    if overlap:
        raise AssertionError(
            f"Leakage: {len(overlap)} PCA-fit IDs occur in final evaluation manifest"
        )
    if len(common) < 100:
        raise ValueError(f"Only {len(common)} common train-healthy IDs available")
    return sorted(common, key=lambda value: int(value))


def fit_pcas(
    train_frames: Mapping[str, pd.DataFrame],
    fit_ids: Sequence[str],
    pca_mode: str = "standardized",
) -> Dict[str, FittedPCA]:
    if pca_mode not in {"standardized", "centered"}:
        raise ValueError(f"Unsupported PCA mode: {pca_mode}")
    fitted: Dict[str, FittedPCA] = {}
    for stage in STAGES:
        matrix = embedding_matrix(train_frames[stage], fit_ids)
        scaler = StandardScaler(
            with_mean=True,
            with_std=(pca_mode == "standardized"),
        )
        transformed = scaler.fit_transform(matrix)
        n_components = min(MAX_PCS, transformed.shape[0] - 1, transformed.shape[1])
        pca = PCA(n_components=n_components, svd_solver="auto", random_state=RANDOM_SEED)
        pca.fit(transformed)
        anchor_pc_signs(pca)
        fitted[stage] = FittedPCA(
            stage=stage,
            fit_ids=list(fit_ids),
            scaler=scaler,
            pca=pca,
            pca_mode=pca_mode,
        )
    return fitted


# NORMATIVE PC ADJUSTMENT — FIT HEALTHY ONLY


def build_nuisance_design(
    cohort_frame: pd.DataFrame,
    healthy_mask: pd.Series,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    frame = cohort_frame.copy()
    age = pd.to_numeric(frame["age"], errors="coerce")
    sex = pd.to_numeric(frame["sex_numeric"], errors="coerce")
    tiv = pd.to_numeric(frame["TIV"], errors="coerce")

    healthy_age_mean = age[healthy_mask].mean()
    age_c = age - healthy_age_mean
    base = pd.DataFrame({
        "age_c": age_c,
        "age_c2": age_c ** 2,
        "sex": sex,
        "sex_x_age_c": sex * age_c,
        "sex_x_age_c2": sex * age_c ** 2,
        "TIV": tiv,
    })

    # Site main effects only. Site-by-age interactions were unstable in small
    # NAKO sites and are not part of the primary stable audit.
    healthy_sites = sorted(frame.loc[healthy_mask, "site"].astype(str).unique())
    site = frame["site"].astype(str)
    site_dummies = pd.DataFrame(index=frame.index)
    for category in healthy_sites[1:]:
        site_dummies[f"site_{category}"] = (site == category).astype(float)

    design = pd.concat([base, site_dummies], axis=1)
    healthy_design = design.loc[healthy_mask]
    medians = healthy_design.median(axis=0)
    design = design.fillna(medians).fillna(0.0)

    means = design.loc[healthy_mask].mean(axis=0)
    scales = design.loc[healthy_mask].std(axis=0, ddof=0).replace(0, 1.0)
    design_z = (design - means) / scales
    return (
        design_z.to_numpy(float),
        healthy_mask.to_numpy(bool),
        {
            "columns": list(design.columns),
            "healthy_age_mean": float(healthy_age_mean),
            "healthy_sites": healthy_sites,
        },
    )


def normative_adjust_pcs(cohort_frame: pd.DataFrame, pc_columns: Sequence[str]) -> pd.DataFrame:
    output = cohort_frame.copy()
    healthy_mask = bool_series(output["fixed_primary_healthy"])
    if healthy_mask.sum() < 20:
        raise ValueError(f"Too few fixed healthy participants in {output['cohort'].iloc[0]}")
    design, healthy_rows, audit = build_nuisance_design(output, healthy_mask)
    pcs = output[list(pc_columns)].to_numpy(float)
    model = Ridge(alpha=RIDGE_ALPHA, fit_intercept=True)
    model.fit(design[healthy_rows], pcs[healthy_rows])
    residual = pcs - model.predict(design)
    healthy_mean = residual[healthy_rows].mean(axis=0)
    healthy_sd = residual[healthy_rows].std(axis=0, ddof=1)
    healthy_sd[healthy_sd == 0] = 1.0
    z = (residual - healthy_mean) / healthy_sd
    for index, column in enumerate(pc_columns):
        output[f"{column}_norm_resid"] = residual[:, index]
        output[f"{column}_norm_z"] = z[:, index]
        # Constant within cohort/stage; required to map the exact tested z-space
        # direction back through PC space to the original latent embedding.
        output[f"{column}_healthy_resid_sd"] = healthy_sd[index]
    output.attrs["nuisance_audit"] = audit
    return output


# EFFECTS AND DIRECTION VECTORS


def primary_pc_effects(coordinates: pd.DataFrame) -> pd.DataFrame:
    rows: List[dict] = []
    tested_pc_columns = [f"PC{index}_norm_z" for index in range(1, PRIMARY_PC_TESTS + 1)]
    for stage in STAGES:
        stage_frame = coordinates[coordinates["stage"] == stage]
        for cohort in COHORTS:
            cohort_frame = stage_frame[stage_frame["cohort"] == cohort]
            ref_mask = bool_series(cohort_frame["fixed_primary_healthy"])
            for instrument in INSTRUMENT_KEYS:
                case_mask = bool_series(cohort_frame[f"{instrument}_primary_case"])
                ref = cohort_frame.loc[ref_mask]
                case = cohort_frame.loc[case_mask]
                if len(ref) < 20 or len(case) < 20:
                    continue
                meta = instrument_metadata(cohort, instrument)
                contrast_rows: List[dict] = []
                for pc_index, column in enumerate(tested_pc_columns, start=1):
                    ref_values = ref[column].to_numpy(float)
                    case_values = case[column].to_numpy(float)
                    g = hedges_g(case_values, ref_values)
                    ci_low, ci_high = bootstrap_g_ci(
                        case_values, ref_values, N_BOOTSTRAP,
                        RANDOM_SEED + 100_000 * pc_index + len(rows),
                    )
                    p = permutation_mean_difference(
                        case_values, ref_values, N_PERMUTATION,
                        RANDOM_SEED + 200_000 * pc_index + len(rows),
                    )
                    contrast_rows.append({
                        "stage": stage,
                        "cohort": cohort,
                        "instrument_key": instrument,
                        **meta,
                        "pc": pc_index,
                        "n_reference": len(ref),
                        "n_case": len(case),
                        "hedges_g": g,
                        "g_ci_low": ci_low,
                        "g_ci_high": ci_high,
                        "permutation_p": p,
                    })
                q = bh_fdr([row["permutation_p"] for row in contrast_rows])
                for row, q_value in zip(contrast_rows, q):
                    row["permutation_q_within_contrast"] = q_value
                rows.extend(contrast_rows)

    result = pd.DataFrame(rows)
    if not result.empty:
        result["permutation_q_across_180_per_model"] = np.nan
        for stage, indices in result.groupby("stage").groups.items():
            # 3 cohorts × 3 instruments × 20 PCs = 180 tests per model.
            result.loc[indices, "permutation_q_across_180_per_model"] = bh_fdr(
                result.loc[indices, "permutation_p"]
            )
    return result

def multivariate_direction_test(
    case: np.ndarray,
    ref: np.ndarray,
    n_perm: int,
    seed: int,
) -> Tuple[np.ndarray, float, float]:
    """Two-sided global mean-shift test using the norm of the PC mean difference."""
    direction = case.mean(axis=0) - ref.mean(axis=0)
    observed = float(np.linalg.norm(direction))
    pooled = np.vstack([case, ref])
    n_case = len(case)
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(n_perm):
        order = rng.permutation(len(pooled))
        perm_direction = (
            pooled[order[:n_case]].mean(axis=0)
            - pooled[order[n_case:]].mean(axis=0)
        )
        exceed += np.linalg.norm(perm_direction) >= observed - 1e-15
    p = (exceed + 1) / (n_perm + 1)
    norm = np.linalg.norm(direction)
    unit = direction / norm if norm > 0 else direction
    return unit, observed, p


def bootstrap_direction_stability(
    case: np.ndarray,
    ref: np.ndarray,
    full_unit_direction: np.ndarray,
    n_boot: int,
    seed: int,
) -> Tuple[float, float, float, float]:
    """Bootstrap stability of the multivariate direction in the same z-PC space.

    Returns median cosine similarity, 95% interval and the fraction of bootstrap
    directions with a positive cosine relative to the full-sample direction.
    """
    rng = np.random.default_rng(seed)
    cosine = np.full(n_boot, np.nan, dtype=float)
    for index in range(n_boot):
        case_boot = case[rng.integers(0, len(case), len(case))]
        ref_boot = ref[rng.integers(0, len(ref), len(ref))]
        direction = case_boot.mean(axis=0) - ref_boot.mean(axis=0)
        norm = np.linalg.norm(direction)
        if norm > 0:
            cosine[index] = float(np.dot(direction / norm, full_unit_direction))
    valid = cosine[np.isfinite(cosine)]
    if len(valid) == 0:
        return np.nan, np.nan, np.nan, np.nan
    low, high = np.percentile(valid, [2.5, 97.5])
    return float(np.median(valid)), float(low), float(high), float(np.mean(valid > 0))


def primary_multivariate_directions(
    coordinates: pd.DataFrame,
    fitted: Mapping[str, FittedPCA],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Test a mean-shift direction in cohort-standardized nuisance-adjusted PC
    coordinates and map that exact tested direction back to latent space.

    If z_j = (residual_j - healthy_mean_j) / healthy_sd_j and the tested score
    is w_z^T z, then its linear coefficient in residual-PC units is
    w_resid_j = w_z_j / healthy_sd_j. The nuisance prediction contributes only
    an offset with respect to the embedding.
    """
    summary_rows: List[dict] = []
    latent_rows: List[dict] = []
    pc_columns = [f"PC{index}_norm_z" for index in range(1, PRIMARY_PC_TESTS + 1)]
    sd_columns = [f"PC{index}_healthy_resid_sd" for index in range(1, PRIMARY_PC_TESTS + 1)]

    for stage in STAGES:
        stage_frame = coordinates[coordinates["stage"] == stage]
        stage_summaries: List[dict] = []
        for cohort in COHORTS:
            cohort_frame = stage_frame[stage_frame["cohort"] == cohort]
            ref_mask = bool_series(cohort_frame["fixed_primary_healthy"])
            if not ref_mask.any():
                continue
            healthy_sds = cohort_frame.loc[ref_mask, sd_columns].iloc[0].to_numpy(float)
            if not np.isfinite(healthy_sds).all() or np.any(healthy_sds <= 0):
                raise ValueError(f"Invalid healthy PC residual SDs for {stage}/{cohort}")
            # They must be constants repeated across rows of a cohort/stage.
            if (cohort_frame[sd_columns].max() - cohort_frame[sd_columns].min()).abs().max() > 1e-12:
                raise AssertionError(f"Healthy residual SD columns vary within {stage}/{cohort}")

            for instrument in INSTRUMENT_KEYS:
                case_mask = bool_series(cohort_frame[f"{instrument}_primary_case"])
                ref = cohort_frame.loc[ref_mask, pc_columns].to_numpy(float)
                case = cohort_frame.loc[case_mask, pc_columns].to_numpy(float)
                if len(ref) < 20 or len(case) < 20:
                    continue
                unit_z, norm, p = multivariate_direction_test(
                    case, ref, N_PERMUTATION,
                    RANDOM_SEED + 300_000 + len(stage_summaries),
                )
                (
                    direction_cosine_median,
                    direction_cosine_ci_low,
                    direction_cosine_ci_high,
                    direction_positive_cosine_rate,
                ) = bootstrap_direction_stability(
                    case, ref, unit_z, N_BOOTSTRAP,
                    RANDOM_SEED + 350_000 + len(stage_summaries),
                )
                meta = instrument_metadata(cohort, instrument)
                pc_residual_coefficients = unit_z / healthy_sds
                result = {
                    "stage": stage,
                    "pca_mode": fitted[stage].pca_mode,
                    "cohort": cohort,
                    "instrument_key": instrument,
                    **meta,
                    "n_reference": len(ref),
                    "n_case": len(case),
                    "pc_dimension": len(pc_columns),
                    "direction_norm_in_norm_z_space": norm,
                    "permutation_p": p,
                    "bootstrap_direction_cosine_median": direction_cosine_median,
                    "bootstrap_direction_cosine_ci_low": direction_cosine_ci_low,
                    "bootstrap_direction_cosine_ci_high": direction_cosine_ci_high,
                    "bootstrap_positive_cosine_rate": direction_positive_cosine_rate,
                    "tested_pc_direction_norm_z_json": json.dumps(unit_z.tolist()),
                    "healthy_pc_resid_sd_json": json.dumps(healthy_sds.tolist()),
                    "mapping_pc_residual_coefficients_json": json.dumps(
                        pc_residual_coefficients.tolist()
                    ),
                }
                stage_summaries.append(result)

                # Exact tested z-space target mapped through PCA and the
                # training-embedding scaling transform.
                model = fitted[stage]
                latent_direction = (
                    model.pca.components_[:len(pc_residual_coefficients)].T
                    @ pc_residual_coefficients
                ) / model.latent_scale()
                latent_norm = np.linalg.norm(latent_direction)
                if latent_norm > 0:
                    latent_direction /= latent_norm
                for dimension, coefficient in enumerate(latent_direction, start=1):
                    latent_rows.append({
                        "stage": stage,
                        "pca_mode": model.pca_mode,
                        "derivation_cohort": cohort,
                        "instrument_key": instrument,
                        **meta,
                        "tested_direction_space": "nuisance_adjusted_PC_norm_z",
                        "latent_dimension": dimension,
                        "coefficient": coefficient,
                    })

        q = bh_fdr([row["permutation_p"] for row in stage_summaries])
        for row, q_value in zip(stage_summaries, q):
            row["permutation_q_across_9_contrasts"] = q_value
        summary_rows.extend(stage_summaries)

    return pd.DataFrame(summary_rows), pd.DataFrame(latent_rows)

def cross_cohort_direction_validation(coordinates: pd.DataFrame) -> pd.DataFrame:
    """
    Derive a fixed direction in UKB nuisance-adjusted standardized PC space
    and apply that same coefficient vector to NAKO standardized PC space.
    Derivation and validation participants are disjoint. PHQ-9 and GAD-7 are
    direct shared-instrument validations; alcohol is exploratory because UKB
    uses full AUDIT and NAKO uses AUDIT-C.
    """
    rows: List[dict] = []
    z_columns = [
        f"PC{index}_norm_z" for index in range(1, PRIMARY_PC_TESTS + 1)
    ]
    for stage in STAGES:
        source = coordinates[
            (coordinates["stage"] == stage) & (coordinates["cohort"] == "UKB")
        ]
        target = coordinates[
            (coordinates["stage"] == stage) & (coordinates["cohort"] == "NAKO")
        ]
        for instrument in ["PHQ9", "GAD7", "AUDIT"]:
            source_ref = source.loc[
                bool_series(source["fixed_primary_healthy"]), z_columns
            ].to_numpy(float)
            source_case = source.loc[
                bool_series(source[f"{instrument}_primary_case"]), z_columns
            ].to_numpy(float)
            if len(source_ref) < 20 or len(source_case) < 20:
                continue
            direction = source_case.mean(axis=0) - source_ref.mean(axis=0)
            norm = np.linalg.norm(direction)
            if norm == 0:
                continue
            direction /= norm

            target_ref = target.loc[
                bool_series(target["fixed_primary_healthy"]), z_columns
            ].to_numpy(float)
            target_case = target.loc[
                bool_series(target[f"{instrument}_primary_case"]), z_columns
            ].to_numpy(float)
            if len(target_ref) < 20 or len(target_case) < 20:
                continue
            ref_score = target_ref @ direction
            case_score = target_case @ direction
            observed = np.mean(case_score) - np.mean(ref_score)
            rng = np.random.default_rng(RANDOM_SEED + 400_000 + len(rows))
            pool = np.concatenate([case_score, ref_score])
            n_case = len(case_score)
            greater = 0
            two_sided = 0
            for _ in range(N_PERMUTATION):
                order = rng.permutation(len(pool))
                diff = np.mean(pool[order[:n_case]]) - np.mean(pool[order[n_case:]])
                greater += diff >= observed - 1e-15
                two_sided += abs(diff) >= abs(observed) - 1e-15
            meta = instrument_metadata("NAKO", instrument)
            rows.append({
                "stage": stage,
                "derivation_cohort": "UKB",
                "validation_cohort": "NAKO",
                "instrument_key": instrument,
                **meta,
                "instrument_comparability": (
                    "same instrument" if instrument in {"PHQ9", "GAD7"}
                    else "exploratory: UKB full AUDIT versus NAKO AUDIT-C"
                ),
                "direction_space": "nuisance_adjusted_PC_norm_z",
                "n_validation_reference": len(ref_score),
                "n_validation_case": len(case_score),
                "validation_mean_difference": observed,
                "validation_hedges_g": hedges_g(case_score, ref_score),
                "one_sided_permutation_p": (greater + 1) / (N_PERMUTATION + 1),
                "two_sided_permutation_p": (two_sided + 1) / (N_PERMUTATION + 1),
            })
    result = pd.DataFrame(rows)
    if not result.empty:
        result["one_sided_q_BH"] = np.nan
        result["two_sided_q_BH"] = np.nan
        for stage, indices in result.groupby("stage").groups.items():
            result.loc[indices, "one_sided_q_BH"] = bh_fdr(
                result.loc[indices, "one_sided_permutation_p"]
            )
            result.loc[indices, "two_sided_q_BH"] = bh_fdr(
                result.loc[indices, "two_sided_permutation_p"]
            )
    return result


# PROVENANCE

def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_provenance(out_dir: Path, args: argparse.Namespace) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(__file__).resolve(), out_dir / "script_used.py")
    shutil.copy2(DEV_SPLIT_MANIFEST_CSV, out_dir / "development_split_manifest_used.csv")
    shutil.copy2(FINAL_MANIFEST_CSV, out_dir / "final_embedding_ID_manifest_used.csv")

    input_paths = [FINAL_MANIFEST_CSV, DEV_SPLIT_MANIFEST_CSV]
    for stage in STAGES:
        input_paths.extend(DEV_TRAIN_FILES[stage])
        for cohort in COHORTS:
            input_paths.extend(EVAL_FILES[stage][cohort])

    records = []
    for path in input_paths:
        file_path = Path(path)
        records.append({
            "path": str(file_path),
            "exists": file_path.exists(),
            "size_bytes": file_path.stat().st_size if file_path.exists() else None,
            "mtime": file_path.stat().st_mtime if file_path.exists() else None,
            # Hash the small manifests and script. Large NPZ hashes are skipped
            # to avoid adding substantial I/O to every run.
            "sha256": sha256_file(file_path)
            if file_path.exists() and file_path.suffix.lower() in {".csv", ".py"}
            else None,
        })
    pd.DataFrame(records).drop_duplicates("path").to_csv(
        out_dir / "input_file_manifest.csv", index=False
    )

    configuration = {
        "pca_mode": PCA_MODE,
        "n_pcs": N_PCS,
        "bootstrap_resamples": N_BOOTSTRAP,
        "permutation_resamples": N_PERMUTATION,
        "random_seed": RANDOM_SEED,
        "ridge_alpha": RIDGE_ALPHA,
        "final_manifest_csv": FINAL_MANIFEST_CSV,
        "development_split_manifest_csv": DEV_SPLIT_MANIFEST_CSV,
        "inputs_json": str(_INPUTS_JSON),
        "out_dir": str(out_dir.resolve()),
        "command_line": sys.argv,
    }
    with open(out_dir / "configuration.json", "w", encoding="utf-8") as handle:
        json.dump(configuration, handle, indent=2)


def save_pca_artifacts(fitted: Mapping[str, FittedPCA], out_dir: Path) -> None:
    for stage, model in fitted.items():
        scale = model.latent_scale()
        np.savez_compressed(
            out_dir / f"pca_model_{stage}.npz",
            stage=np.asarray(stage),
            pca_mode=np.asarray(model.pca_mode),
            fit_ids=np.asarray(model.fit_ids, dtype=object),
            scaler_mean=np.asarray(model.scaler.mean_, dtype=float),
            scaler_scale=np.asarray(scale, dtype=float),
            pca_components=np.asarray(model.pca.components_, dtype=float),
            explained_variance=np.asarray(model.pca.explained_variance_, dtype=float),
            explained_variance_ratio=np.asarray(model.pca.explained_variance_ratio_, dtype=float),
            pca_mean=np.asarray(model.pca.mean_, dtype=float),
        )


# MAIN


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Leakage-controlled 20-PC directional embedding analysis"
    )
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--permutations", type=int, default=10_000)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(os.environ.get("CNM_DIRECTIONAL_DIR", "<CNM_DIRECTIONAL_DIR>")) / "source_results",
    )
    return parser.parse_args()


def main() -> None:
    global N_BOOTSTRAP, N_PERMUTATION, OUT_DIR
    args = parse_args()
    if args.bootstrap < 1 or args.permutations < 1:
        raise ValueError("Bootstrap and permutation counts must be positive")
    N_BOOTSTRAP = int(args.bootstrap)
    N_PERMUTATION = int(args.permutations)
    OUT_DIR = Path(args.out_dir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_provenance(OUT_DIR, args)

    manifest = pd.read_csv(FINAL_MANIFEST_CSV, dtype={"ID": str})
    manifest["ID"] = normalize_id(manifest["ID"])
    manifest["fixed_primary_healthy"] = bool_series(manifest["fixed_primary_healthy"])
    for instrument in INSTRUMENT_KEYS:
        manifest[f"{instrument}_primary_case"] = bool_series(
            manifest[f"{instrument}_primary_case"]
        )
    if manifest.duplicated(["cohort", "ID"]).any():
        raise ValueError("Duplicate cohort-ID pairs in final manifest")

    split_manifest = pd.read_csv(DEV_SPLIT_MANIFEST_CSV, dtype={"ID": str})
    split_manifest["ID"] = normalize_id(split_manifest["ID"])

    train_frames = {
        stage: load_embedding_files(DEV_TRAIN_FILES[stage], f"{stage} train")
        for stage in STAGES
    }
    fit_ids = prepare_fit_ids(split_manifest, train_frames, manifest)
    fitted = fit_pcas(train_frames, fit_ids, pca_mode=PCA_MODE)
    save_pca_artifacts(fitted, OUT_DIR)

    pd.DataFrame({"cohort": "NAKO", "ID": fit_ids, "fit_role": "common_train_healthy"}).to_csv(
        OUT_DIR / "pca_fit_ids.csv", index=False
    )

    fit_audit_rows = []
    explained_rows = []
    loading_rows = []
    for stage, model in fitted.items():
        fit_audit_rows.append({
            "stage": stage,
            "n_fit_ids": len(model.fit_ids),
            "embedding_dimensions": model.pca.components_.shape[1],
            "n_pcs": model.pca.n_components_,
            "evaluation_overlap": len(set(model.fit_ids) & set(manifest["ID"])),
        })
        cumulative = 0.0
        for pc_index, value in enumerate(model.pca.explained_variance_ratio_, start=1):
            cumulative += value
            explained_rows.append({
                "stage": stage,
                "pc": pc_index,
                "explained_variance_ratio": value,
                "cumulative_explained_variance": cumulative,
            })
        for pc_index, loading in enumerate(model.pca.components_, start=1):
            for latent_dimension, coefficient in enumerate(loading, start=1):
                loading_rows.append({
                    "stage": stage,
                    "pc": pc_index,
                    "latent_dimension": latent_dimension,
                    "standardized_embedding_loading": coefficient,
                    "raw_embedding_linear_coefficient": coefficient / model.latent_scale()[latent_dimension - 1],
                })

    pd.DataFrame(fit_audit_rows).to_csv(OUT_DIR / "pca_fit_audit.csv", index=False)
    pd.DataFrame(explained_rows).to_csv(OUT_DIR / "pca_explained_variance.csv", index=False)
    pd.DataFrame(loading_rows).to_csv(OUT_DIR / "pca_loadings.csv", index=False)

    coordinate_blocks: List[pd.DataFrame] = []
    coverage_rows: List[dict] = []
    for stage in STAGES:
        for cohort in COHORTS:
            eval_frame = load_embedding_files(EVAL_FILES[stage][cohort], f"{stage} {cohort} eval")
            cohort_manifest = manifest[manifest["cohort"] == cohort].copy()
            available = set(eval_frame["ID"])
            required = set(cohort_manifest["ID"])
            missing = required - available
            extra = available - required
            coverage_rows.append({
                "stage": stage,
                "cohort": cohort,
                "manifest_n": len(required),
                "embedding_n": len(available),
                "missing_manifest_ids": len(missing),
                "extra_embedding_ids": len(extra),
                "coverage_fraction": (len(required) - len(missing)) / len(required),
            })
            if missing:
                raise ValueError(
                    f"{stage}/{cohort}: missing {len(missing)} final IDs; first={sorted(missing)[:5]}"
                )

            ordered_ids = cohort_manifest["ID"].tolist()
            matrix = embedding_matrix(eval_frame, ordered_ids)
            model = fitted[stage]
            coordinates = model.pca.transform(model.scaler.transform(matrix))
            pc_columns = [f"PC{index}" for index in range(1, coordinates.shape[1] + 1)]
            coordinate_frame = cohort_manifest.reset_index(drop=True).copy()
            coordinate_frame["stage"] = stage
            for index, column in enumerate(pc_columns):
                coordinate_frame[column] = coordinates[:, index]
            coordinate_frame = normative_adjust_pcs(coordinate_frame, pc_columns)
            coordinate_blocks.append(coordinate_frame)

    pd.DataFrame(coverage_rows).to_csv(OUT_DIR / "embedding_coverage_audit.csv", index=False)
    coordinates = pd.concat(coordinate_blocks, ignore_index=True)
    coordinates.to_csv(OUT_DIR / "subject_level_pc_coordinates.csv", index=False)

    effects = primary_pc_effects(coordinates)
    effects.to_csv(OUT_DIR / "primary_pc_effects.csv", index=False)

    directions, latent_directions = primary_multivariate_directions(coordinates, fitted)
    directions.to_csv(OUT_DIR / "primary_multivariate_directions.csv", index=False)
    latent_directions.to_csv(OUT_DIR / "latent_direction_vectors.csv", index=False)

    validation = cross_cohort_direction_validation(coordinates)
    validation.to_csv(OUT_DIR / "cross_cohort_direction_validation.csv", index=False)

    print("DONE")
    print(f"PCA fit IDs: {len(fit_ids)}")
    print(f"Subject-coordinate rows: {len(coordinates)}")
    print(f"Outputs: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
