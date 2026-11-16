#!/usr/bin/env python3
"""
UK Biobank and FOR2107 diagnosis directions from the adjusted PCs.

10,000 label permutations of the 20-PC centroid-distance norm; BH-FDR within
model and diagnosis family.
"""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("CNM_DIRECTIONAL_DIR", "<CNM_DIRECTIONAL_DIR>"))
COORDINATES = ROOT / "source_results" / "subject_level_pc_coordinates.csv"
OUTPUT = ROOT / "tables" / "Table_diagnosis_full20D_permutation.csv"
EXCLUSIONS = ROOT / "tables" / "Table_diagnosis_groups_excluded_small_n.csv"

PCS = [f"PC{i}_norm_z" for i in range(1, 21)]
N_PERMUTATIONS = 10_000
MINIMUM_GROUP_SIZE = 20
RANDOM_SEED = 20260804
MODEL_LABEL = {"A_latent": "CNM", "B_latent": "DNM"}

FAMILIES = {
    "UKB_ICD10": {
        "cohort": "UKB",
        "groups": [
            ("UKB_AUD_icd10", "Alcohol-use disorder"),
            ("UKB_MDD_icd10", "Depressive disorder"),
            ("UKB_ANX_icd10", "Anxiety disorder"),
            ("UKB_SCZ_icd10", "Schizophrenia"),
            ("UKB_BIPOLAR_icd10", "Bipolar disorder"),
            ("UKB_ADHD_icd10", "ADHD"),
            ("UKB_BPD_icd10", "Borderline personality disorder"),
        ],
    },
    "UKB_self_report": {
        "cohort": "UKB",
        "groups": [
            ("UKB_MDD_self_report", "Self-reported depression"),
            ("UKB_ANX_self_report", "Self-reported anxiety"),
        ],
    },
    "FOR2107_individual": {
        "cohort": "FOR2107",
        "groups": [
            ("FOR2107_is_mdd", "Major depressive disorder"),
            ("FOR2107_is_bipolar", "Bipolar disorder"),
            ("FOR2107_is_psychotic", "Psychotic disorder"),
            ("FOR2107_is_gad", "Generalized anxiety disorder"),
            ("FOR2107_is_panic", "Panic disorder"),
            ("FOR2107_is_social_anxiety", "Social anxiety disorder"),
            ("FOR2107_is_specific_phobia", "Specific phobia"),
            ("FOR2107_is_agoraphobia", "Agoraphobia"),
            ("FOR2107_is_ocd", "Obsessive-compulsive disorder"),
            ("FOR2107_is_ptsd", "Post-traumatic stress disorder"),
            ("FOR2107_is_eating_disorder", "Eating disorder"),
            ("FOR2107_is_alcohol_use", "Alcohol-use disorder"),
            ("FOR2107_is_other_substance", "Other substance-use disorder"),
        ],
    },
    "FOR2107_composite": {
        "cohort": "FOR2107",
        "groups": [
            ("FOR2107_is_affective_any", "Any affective disorder"),
            ("FOR2107_is_anxiety_any", "Any anxiety disorder"),
            ("FOR2107_is_substance_any", "Any substance-use disorder"),
        ],
    },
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


def permutation_test(
    case: np.ndarray,
    reference: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, float]:
    observed = case.mean(axis=0) - reference.mean(axis=0)
    observed_norm = float(np.linalg.norm(observed))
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

    return observed, (exceedances + 1) / (N_PERMUTATIONS + 1)


def main() -> None:
    coordinates = pd.read_csv(COORDINATES, low_memory=False)
    rows: list[dict] = []
    exclusions: list[dict] = []

    for stage in ["A_latent", "B_latent"]:
        for family_index, (family, definition) in enumerate(FAMILIES.items()):
            cohort = definition["cohort"]
            subset = coordinates[
                (coordinates["stage"] == stage)
                & (coordinates["cohort"] == cohort)
            ]
            reference_mask = as_bool(subset["fixed_primary_healthy"])
            reference = subset.loc[reference_mask, PCS].to_numpy(float)
            family_indices: list[int] = []

            for group_index, (flag, label) in enumerate(definition["groups"]):
                case_mask = as_bool(subset[flag])
                case = subset.loc[case_mask, PCS].to_numpy(float)

                if len(case) < MINIMUM_GROUP_SIZE:
                    exclusions.append(
                        {
                            "stage": stage,
                            "model": MODEL_LABEL[stage],
                            "family": family,
                            "cohort": cohort,
                            "diagnosis": label,
                            "n_case": len(case),
                            "reason": f"n < {MINIMUM_GROUP_SIZE}",
                        }
                    )
                    continue

                overlap = int((case_mask & reference_mask).sum())
                if overlap:
                    raise RuntimeError(
                        f"{stage}/{family}/{label}: reference-case overlap={overlap}"
                    )

                direction, p_value = permutation_test(
                    case,
                    reference,
                    RANDOM_SEED
                    + (0 if stage == "A_latent" else 1_000_000)
                    + family_index * 10_000
                    + group_index * 100,
                )
                direction_norm = float(np.linalg.norm(direction))
                unit_direction = direction / direction_norm

                rows.append(
                    {
                        "stage": stage,
                        "model": MODEL_LABEL[stage],
                        "family": family,
                        "cohort": cohort,
                        "diagnosis_flag": flag,
                        "diagnosis": label,
                        "n_reference": len(reference),
                        "n_case": len(case),
                        "reference_case_overlap": overlap,
                        "direction_norm_20D": direction_norm,
                        "permutation_p": float(p_value),
                        "arrow_PC1": float(direction[0]),
                        "arrow_PC2": float(direction[1]),
                        "arrow_PC3": float(direction[2]),
                        "fraction_20D_energy_in_PC1_PC2_PC3": float(
                            np.sum(unit_direction[:3] ** 2)
                        ),
                    }
                )
                family_indices.append(len(rows) - 1)

            if family_indices:
                q_values = bh_fdr(
                    np.array(
                        [
                            rows[index]["permutation_p"]
                            for index in family_indices
                        ]
                    )
                )
                for index, q_value in zip(family_indices, q_values):
                    rows[index][
                        "permutation_q_within_model_family"
                    ] = float(q_value)

    pd.DataFrame(rows).to_csv(OUTPUT, index=False)
    pd.DataFrame(exclusions).to_csv(EXCLUSIONS, index=False)
    print(f"Saved {len(rows)} diagnosis contrasts to {OUTPUT}")


if __name__ == "__main__":
    main()
