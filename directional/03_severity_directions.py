#!/usr/bin/env python3
"""
Severity-bin directions for all instruments (20-PC permutation tests).

Input:  $CNM_DIRECTIONAL_DIR/source_results/subject_level_pc_coordinates.csv
Output: $CNM_DIRECTIONAL_DIR/tables/Table_all_instrument_severity_bootstrap_permutation.csv
        $CNM_DIRECTIONAL_DIR/tables/Table_severity_bins_excluded_small_n.csv
"""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("CNM_DIRECTIONAL_DIR", "<CNM_DIRECTIONAL_DIR>"))
COORDINATES = ROOT / "source_results" / "subject_level_pc_coordinates.csv"
OUTPUT = ROOT / "tables" / "Table_all_instrument_severity_bootstrap_permutation.csv"
EXCLUSIONS = ROOT / "tables" / "Table_severity_bins_excluded_small_n.csv"

N_PERMUTATIONS = 10_000
N_VISUAL_BOOTSTRAPS = 2_000
MINIMUM_GROUP_SIZE = 20
RANDOM_SEED = 20260804
PCS = [f"PC{i}_norm_z" for i in range(1, 21)]

MODEL_LABEL = {"A_latent": "CNM", "B_latent": "DNM"}

DEFINITIONS = {
    "UKB": [
        ("PHQ9", "PHQ-9", ["mild", "moderate", "moderately severe", "severe"]),
        ("GAD7", "GAD-7", ["mild", "moderate", "severe"]),
        ("AUDIT", "AUDIT", ["hazardous", "harmful", "possible dependence"]),
    ],
    "NAKO": [
        ("PHQ9", "PHQ-9", ["mild", "moderate", "moderately severe", "severe"]),
        ("GAD7", "GAD-7", ["mild", "moderate", "severe"]),
        ("AUDIT", "AUDIT-C", ["score 3", "score 4-7", "score 8-9", "score 10-12"]),
    ],
    "FOR2107": [
        ("PHQ9", "BDI-II", ["mild", "moderate", "severe"]),
        ("GAD7", "STAI-S", ["40-54", "55-64", ">=65"]),
        ("AUDIT", "AUDIT", ["hazardous", "harmful", "possible dependence"]),
    ],
}


def as_bool(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def bh_fdr(values: np.ndarray) -> np.ndarray:
    p = np.asarray(values, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    output = np.empty_like(ranked)
    output[order] = np.clip(ranked, 0, 1)
    return output


def analyze_group(
    case: np.ndarray,
    reference: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, float, dict[str, float]]:
    observed = case.mean(axis=0) - reference.mean(axis=0)
    observed_norm = float(np.linalg.norm(observed))
    observed_unit = observed / observed_norm

    pooled = np.vstack([case, reference])
    pooled_sum = pooled.sum(axis=0)
    n_case = len(case)
    n_reference = len(reference)
    rng = np.random.default_rng(seed)
    exceedances = 0

    for _ in range(N_PERMUTATIONS):
        selected = rng.choice(len(pooled), size=n_case, replace=False)
        case_sum = pooled[selected].sum(axis=0)
        permuted = (
            case_sum / n_case
            - (pooled_sum - case_sum) / n_reference
        )
        exceedances += np.linalg.norm(permuted) >= observed_norm - 1e-15

    permutation_p = (exceedances + 1) / (N_PERMUTATIONS + 1)

    rng = np.random.default_rng(seed + 1_000_000)
    endpoints = np.empty((N_VISUAL_BOOTSTRAPS, 3), float)
    norms = np.empty(N_VISUAL_BOOTSTRAPS, float)
    cosines = np.empty(N_VISUAL_BOOTSTRAPS, float)

    cursor = 0
    batch_size = 20
    while cursor < N_VISUAL_BOOTSTRAPS:
        batch = min(batch_size, N_VISUAL_BOOTSTRAPS - cursor)
        case_indices = rng.integers(0, n_case, size=(batch, n_case))
        reference_indices = rng.integers(
            0,
            n_reference,
            size=(batch, n_reference),
        )
        directions = (
            case[case_indices].mean(axis=1)
            - reference[reference_indices].mean(axis=1)
        )
        direction_norms = np.linalg.norm(directions, axis=1)
        endpoints[cursor:cursor + batch] = directions[:, :3]
        norms[cursor:cursor + batch] = direction_norms
        cosines[cursor:cursor + batch] = (
            directions @ observed_unit
        ) / direction_norms
        cursor += batch

    covariance = np.cov(endpoints, rowvar=False)
    bootstrap = {
        "norm_ci_low": float(np.percentile(norms, 2.5)),
        "norm_ci_high": float(np.percentile(norms, 97.5)),
        "cosine_median": float(np.median(cosines)),
        "cosine_ci_low": float(np.percentile(cosines, 2.5)),
        "cosine_ci_high": float(np.percentile(cosines, 97.5)),
        "cov_11": float(covariance[0, 0]),
        "cov_12": float(covariance[0, 1]),
        "cov_13": float(covariance[0, 2]),
        "cov_22": float(covariance[1, 1]),
        "cov_23": float(covariance[1, 2]),
        "cov_33": float(covariance[2, 2]),
    }
    return observed, float(permutation_p), bootstrap


def main() -> None:
    coordinates = pd.read_csv(COORDINATES, low_memory=False)
    results: list[dict] = []
    exclusions: list[dict] = []

    for stage in ["A_latent", "B_latent"]:
        for cohort, instruments in DEFINITIONS.items():
            subset = coordinates[
                (coordinates["stage"] == stage)
                & (coordinates["cohort"] == cohort)
            ].copy()

            model_cohort_indices: list[int] = []

            for instrument_index, (key, label, bins) in enumerate(instruments):
                reference_mask = as_bool(
                    subset[f"{key}_low_score_reference_eligible"]
                )
                reference = subset.loc[reference_mask, PCS].to_numpy(float)
                family_indices: list[int] = []

                for bin_index, bin_label in enumerate(bins):
                    case_mask = (
                        subset[f"{key}_severity_bin"]
                        .astype(str)
                        .eq(bin_label)
                    )
                    case = subset.loc[case_mask, PCS].to_numpy(float)

                    if len(case) < MINIMUM_GROUP_SIZE:
                        exclusions.append(
                            {
                                "stage": stage,
                                "model": MODEL_LABEL[stage],
                                "cohort": cohort,
                                "instrument": label,
                                "severity_bin": bin_label,
                                "n_bin": len(case),
                                "reason": f"n < {MINIMUM_GROUP_SIZE}",
                            }
                        )
                        continue

                    seed = (
                        RANDOM_SEED
                        + (0 if stage == "A_latent" else 1_000_000)
                        + list(DEFINITIONS).index(cohort) * 100_000
                        + instrument_index * 10_000
                        + bin_index * 100
                        + len(results)
                    )
                    direction, permutation_p, bootstrap = analyze_group(
                        case,
                        reference,
                        seed,
                    )
                    direction_norm = float(np.linalg.norm(direction))
                    unit_direction = direction / direction_norm

                    results.append(
                        {
                            "stage": stage,
                            "model": MODEL_LABEL[stage],
                            "cohort": cohort,
                            "instrument_key": key,
                            "instrument_label": label,
                            "severity_bin": bin_label,
                            "severity_order": bin_index + 1,
                            "n_reference": len(reference),
                            "n_bin": len(case),
                            "direction_norm_20D": direction_norm,
                            "permutation_p": permutation_p,
                            "delta_PC1": float(direction[0]),
                            "delta_PC2": float(direction[1]),
                            "delta_PC3": float(direction[2]),
                            "fraction_20D_energy_in_PC1_PC2_PC3": float(
                                np.sum(unit_direction[:3] ** 2)
                            ),
                            "visual_bootstrap_draws": N_VISUAL_BOOTSTRAPS,
                            "permutation_draws": N_PERMUTATIONS,
                            **bootstrap,
                        }
                    )
                    family_indices.append(len(results) - 1)
                    model_cohort_indices.append(len(results) - 1)

                if family_indices:
                    q_values = bh_fdr(
                        np.array(
                            [
                                results[index]["permutation_p"]
                                for index in family_indices
                            ]
                        )
                    )
                    for index, q_value in zip(family_indices, q_values):
                        results[index][
                            "permutation_q_within_instrument"
                        ] = float(q_value)

            if model_cohort_indices:
                q_values = bh_fdr(
                    np.array(
                        [
                            results[index]["permutation_p"]
                            for index in model_cohort_indices
                        ]
                    )
                )
                for index, q_value in zip(model_cohort_indices, q_values):
                    results[index][
                        "permutation_q_across_all_bins_in_model_cohort"
                    ] = float(q_value)

    result_frame = pd.DataFrame(results)
    result_frame["permutation_q_across_all_28_bins_per_model"] = np.nan
    for stage, indices in result_frame.groupby("stage").groups.items():
        result_frame.loc[
            indices,
            "permutation_q_across_all_28_bins_per_model",
        ] = bh_fdr(result_frame.loc[indices, "permutation_p"].to_numpy(float))

    result_frame.to_csv(OUTPUT, index=False)
    pd.DataFrame(exclusions).to_csv(EXCLUSIONS, index=False)

    print(f"Saved {len(result_frame)} comparisons to {OUTPUT}")
    print(f"Saved {len(exclusions)} exclusions to {EXCLUSIONS}")


if __name__ == "__main__":
    main()
