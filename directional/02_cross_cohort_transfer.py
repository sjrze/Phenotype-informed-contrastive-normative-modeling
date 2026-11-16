#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fixed-direction transfer from UK Biobank to NAKO.

A direction derived in UK Biobank (nuisance-adjusted, standardized PC space) is
applied unchanged to NAKO. PCA, nuisance models and groups are not refitted.
PHQ-9 and GAD-7 are same-instrument transfers; alcohol is exploratory (UKB
alcohol score vs NAKO AUDIT-C).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

STAGES = ["A_latent", "B_latent"]
INSTRUMENTS = ["PHQ9", "GAD7", "AUDIT"]
N_PCS = 20
META = {
    "PHQ9": ("PHQ-9", ">=10", "same instrument"),
    "GAD7": ("GAD-7", ">=10", "same instrument"),
    "AUDIT": (
        "AUDIT-C",
        ">=8",
        "exploratory: UKB full AUDIT versus NAKO AUDIT-C",
    ),
}


def bool_series(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def bh_fdr(pvalues: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    out = np.empty_like(q)
    out[order] = q
    return out


def hedges_g(case: np.ndarray, ref: np.ndarray) -> float:
    case = np.asarray(case, float)
    ref = np.asarray(ref, float)
    pooled = np.sqrt(
        ((len(case) - 1) * np.var(case, ddof=1)
         + (len(ref) - 1) * np.var(ref, ddof=1))
        / (len(case) + len(ref) - 2)
    )
    if not np.isfinite(pooled) or pooled <= 0:
        return np.nan
    d = (np.mean(case) - np.mean(ref)) / pooled
    df = len(case) + len(ref) - 2
    return float((1 - 3 / (4 * df - 1)) * d)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coordinates", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--permutations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260804)
    parser.add_argument(
        "--exclude-nako-site",
        action="append",
        default=[],
        help="Optional NAKO site value to exclude; may be supplied repeatedly.",
    )
    args = parser.parse_args()
    if args.permutations < 1:
        raise ValueError("permutations must be positive")

    frame = pd.read_csv(args.coordinates, dtype={"ID": str}, low_memory=False)
    z_cols = [f"PC{i}_norm_z" for i in range(1, N_PCS + 1)]
    resid_cols = [f"PC{i}_norm_resid" for i in range(1, N_PCS + 1)]
    sd_cols = [f"PC{i}_healthy_resid_sd" for i in range(1, N_PCS + 1)]
    required = {
        "stage", "cohort", "ID", "site", "fixed_primary_healthy",
        *z_cols, *resid_cols, *sd_cols,
        *[f"{instrument}_primary_case" for instrument in INSTRUMENTS],
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing coordinate columns: {sorted(missing)}")

    rows = []
    row_index = 0
    for stage in STAGES:
        source = frame[(frame["stage"] == stage) & (frame["cohort"] == "UKB")].copy()
        target = frame[(frame["stage"] == stage) & (frame["cohort"] == "NAKO")].copy()
        if args.exclude_nako_site:
            target = target[~target["site"].astype(str).isin(set(args.exclude_nako_site))].copy()

        source_ref_mask = bool_series(source["fixed_primary_healthy"])
        target_ref_mask = bool_series(target["fixed_primary_healthy"])
        source_sds = source.loc[source_ref_mask, sd_cols].iloc[0].to_numpy(float)
        if not np.isfinite(source_sds).all() or np.any(source_sds <= 0):
            raise ValueError(f"Invalid UKB healthy residual SDs for {stage}")

        for instrument in INSTRUMENTS:
            source_ref_z = source.loc[source_ref_mask, z_cols].to_numpy(float)
            source_case_z = source.loc[
                bool_series(source[f"{instrument}_primary_case"]), z_cols
            ].to_numpy(float)
            unit_z = source_case_z.mean(axis=0) - source_ref_z.mean(axis=0)
            unit_norm = np.linalg.norm(unit_z)
            if unit_norm <= 0:
                raise ValueError(f"Zero UKB direction for {stage}/{instrument}")
            unit_z /= unit_norm
            fixed_residual_coefficients = unit_z / source_sds

            target_ref = target.loc[target_ref_mask, resid_cols].to_numpy(float)
            target_case = target.loc[
                bool_series(target[f"{instrument}_primary_case"]), resid_cols
            ].to_numpy(float)
            ref_score = target_ref @ fixed_residual_coefficients
            case_score = target_case @ fixed_residual_coefficients
            observed = float(case_score.mean() - ref_score.mean())

            rng = np.random.default_rng(args.seed + 400_000 + row_index)
            pooled = np.concatenate([case_score, ref_score])
            n_case = len(case_score)
            greater = 0
            two_sided = 0
            for _ in range(args.permutations):
                order = rng.permutation(len(pooled))
                difference = (
                    pooled[order[:n_case]].mean()
                    - pooled[order[n_case:]].mean()
                )
                greater += difference >= observed - 1e-15
                two_sided += abs(difference) >= abs(observed) - 1e-15

            label, threshold, comparability = META[instrument]
            rows.append({
                "stage": stage,
                "derivation_cohort": "UKB",
                "validation_cohort": "NAKO",
                "instrument_key": instrument,
                "instrument_label": label,
                "threshold_label": threshold,
                "instrument_comparability": comparability,
                "direction_space": "fixed_UKB_residual_PC_coefficients",
                "validation_matches_latent_mapping_direction": True,
                "excluded_nako_sites": json.dumps(args.exclude_nako_site),
                "n_validation_reference": len(ref_score),
                "n_validation_case": len(case_score),
                "validation_mean_difference": observed,
                "validation_hedges_g": hedges_g(case_score, ref_score),
                "one_sided_permutation_p": (greater + 1) / (args.permutations + 1),
                "two_sided_permutation_p": (two_sided + 1) / (args.permutations + 1),
                "source_tested_pc_direction_norm_z_json": json.dumps(unit_z.tolist()),
                "fixed_residual_pc_coefficients_json": json.dumps(
                    fixed_residual_coefficients.tolist()
                ),
            })
            row_index += 1

    result = pd.DataFrame(rows)
    result["one_sided_q_BH"] = np.nan
    result["two_sided_q_BH"] = np.nan
    for _, indices in result.groupby("stage").groups.items():
        result.loc[indices, "one_sided_q_BH"] = bh_fdr(
            result.loc[indices, "one_sided_permutation_p"]
        )
        result.loc[indices, "two_sided_q_BH"] = bh_fdr(
            result.loc[indices, "two_sided_permutation_p"]
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print(result[[
        "stage", "instrument_label", "n_validation_reference",
        "n_validation_case", "validation_hedges_g",
        "two_sided_permutation_p", "two_sided_q_BH",
    ]].to_string(index=False))
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
