#!/usr/bin/env python3
"""Bootstrap PC1-PC2 endpoint ellipses for the diagnosis directions (figures)."""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("CNM_DIRECTIONAL_DIR", "<CNM_DIRECTIONAL_DIR>"))
COORDINATES = ROOT / "source_results" / "subject_level_pc_coordinates.csv"
DIAGNOSIS = ROOT / "tables" / "Table_diagnosis_full20D_permutation.csv"
OUTPUT = ROOT / "tables" / "Table_diagnosis_2D_bootstrap_summary.csv"

N_BOOTSTRAP = 2_000
RANDOM_SEED = 20260804
PC_COLUMNS = ["PC1_norm_z", "PC2_norm_z"]


def as_bool(series):
    return series.astype(str).str.strip().str.lower().isin(
        {"true", "1", "yes"}
    )


def bootstrap_means(values, n_bootstrap, seed, batch_size=25):
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    output = np.empty((n_bootstrap, values.shape[1]), float)
    cursor = 0
    while cursor < n_bootstrap:
        batch = min(batch_size, n_bootstrap - cursor)
        indices = rng.integers(
            0,
            len(values),
            size=(batch, len(values)),
        )
        output[cursor:cursor + batch] = values[indices].mean(axis=1)
        cursor += batch
    return output


def ellipse_parameters(covariance):
    chi2_95 = 5.991464547
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.clip(eigenvalues[order], 0, None)
    eigenvectors = eigenvectors[:, order]
    angle = np.degrees(
        np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0])
    )
    width, height = 2 * np.sqrt(eigenvalues * chi2_95)
    return float(width), float(height), float(angle)


def main():
    coordinates = pd.read_csv(COORDINATES, low_memory=False)
    diagnosis = pd.read_csv(DIAGNOSIS)
    stages = ["A_latent", "B_latent"]

    reference_bootstrap = {}
    for stage in stages:
        for cohort in ["UKB", "FOR2107"]:
            subset = coordinates[
                (coordinates["stage"] == stage)
                & (coordinates["cohort"] == cohort)
            ]
            reference = subset.loc[
                as_bool(subset["fixed_primary_healthy"]),
                PC_COLUMNS,
            ].to_numpy(float)
            reference_bootstrap[(stage, cohort)] = bootstrap_means(
                reference,
                N_BOOTSTRAP,
                RANDOM_SEED
                + (0 if stage == "A_latent" else 1_000_000)
                + (0 if cohort == "UKB" else 100_000),
            )

    rows = []
    for row_index, row in diagnosis.iterrows():
        stage = row["stage"]
        cohort = row["cohort"]
        subset = coordinates[
            (coordinates["stage"] == stage)
            & (coordinates["cohort"] == cohort)
        ]
        case = subset.loc[
            as_bool(subset[row["diagnosis_flag"]]),
            PC_COLUMNS,
        ].to_numpy(float)
        case_bootstrap = bootstrap_means(
            case,
            N_BOOTSTRAP,
            RANDOM_SEED + 2_000_000 + row_index * 101,
        )
        endpoints = (
            case_bootstrap - reference_bootstrap[(stage, cohort)]
        )
        covariance = np.cov(endpoints, rowvar=False)
        width, height, angle = ellipse_parameters(covariance)

        record = row.to_dict()
        record.update(
            {
                "visual_bootstrap_draws": N_BOOTSTRAP,
                "ellipse_width_95": width,
                "ellipse_height_95": height,
                "ellipse_angle_degrees": angle,
                "bootstrap_PC1_ci_low": np.percentile(
                    endpoints[:, 0], 2.5
                ),
                "bootstrap_PC1_ci_high": np.percentile(
                    endpoints[:, 0], 97.5
                ),
                "bootstrap_PC2_ci_low": np.percentile(
                    endpoints[:, 1], 2.5
                ),
                "bootstrap_PC2_ci_high": np.percentile(
                    endpoints[:, 1], 97.5
                ),
            }
        )
        rows.append(record)

    pd.DataFrame(rows).to_csv(OUTPUT, index=False)
    print(f"Saved {len(rows)} diagnosis directions to {OUTPUT}")


if __name__ == "__main__":
    main()
