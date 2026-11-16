#!/usr/bin/env python3
"""
Build the private three-model analysis frame.

Joins the frozen participant manifest (Full CNM and DNM corrected BAG) with the
age predictions of the healthy-only CNM and DNM, and applies Stage-1 confound
correction to the healthy-only CNM:

    raw BAG ~ 1 + age + age^2 + sex + TIV + sex*age + sex*age^2 + site dummies

fitted within each cohort in the original HEALTHY rows and applied to all
participants. The same correction is applied to the DNM predictions and
compared with the frozen DNM BAG; the run stops if the maximum difference
exceeds --max-dnm-qc-error. If the Full-CNM prediction exports are given
(--full-ukb/--full-nako/--full-for), the same correction is rebuilt for Full
CNM and compared with its frozen BAG (reported in the QC file, not enforced).

The output frame contains participant-level data and must stay private.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

COHORTS = ("UKB", "NAKO", "FOR2107")
BOOL_COLS = [
    "fixed_primary_healthy", "any_primary_symptom_case",
    "PHQ9_primary_case", "PHQ9_low_score_reference_eligible",
    "GAD7_primary_case", "GAD7_low_score_reference_eligible",
    "AUDIT_primary_case", "AUDIT_low_score_reference_eligible",
    "UKB_secondary_AUDITC_ge8_case", "UKB_secondary_AUDITC_low_0_2_reference_eligible",
]


def normalize_id(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def as_bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def canonical_site(series: pd.Series) -> pd.Series:
    raw = series.astype(str).str.strip()
    numeric = pd.to_numeric(series, errors="coerce")
    out = raw.copy()
    finite = numeric.notna()
    out.loc[finite] = numeric.loc[finite].map(lambda x: f"{float(x):g}")
    return out


def stage1_design(frame: pd.DataFrame, site_levels: Iterable[str]) -> np.ndarray:
    age = pd.to_numeric(frame["age"], errors="coerce").to_numpy(float)
    sex = pd.to_numeric(frame["sex_numeric"], errors="coerce").to_numpy(float)
    tiv = pd.to_numeric(frame["TIV"], errors="coerce").to_numpy(float)
    site = canonical_site(frame["site"])
    columns = [
        np.ones(len(frame), dtype=float),
        age,
        age ** 2,
        sex,
        tiv,
        sex * age,
        sex * age ** 2,
    ]
    site_levels = list(site_levels)
    # Drop the first site as the reference level.
    columns.extend((site == level).to_numpy(float) for level in site_levels[1:])
    return np.column_stack(columns)


def fit_stage1(fit_frame: pd.DataFrame, apply_frame: pd.DataFrame, raw_col: str) -> tuple[np.ndarray, dict]:
    levels = sorted(canonical_site(fit_frame["site"]).dropna().unique().tolist())
    X_fit = stage1_design(fit_frame, levels)
    y_fit = pd.to_numeric(fit_frame[raw_col], errors="coerce").to_numpy(float)
    valid = np.isfinite(y_fit) & np.all(np.isfinite(X_fit), axis=1)
    if valid.sum() < 50:
        raise RuntimeError(f"Too few valid Stage-1 healthy rows: {valid.sum()}")
    beta = np.linalg.lstsq(X_fit[valid], y_fit[valid], rcond=None)[0]
    X_all = stage1_design(apply_frame, levels)
    raw = pd.to_numeric(apply_frame[raw_col], errors="coerce").to_numpy(float)
    corrected = raw - X_all @ beta
    audit = {
        "fit_n_rows_before_finite_filter": int(len(fit_frame)),
        "fit_n_rows": int(valid.sum()),
        "n_site_levels": int(len(levels)),
        "site_levels": levels,
        "n_coefficients": int(len(beta)),
        "formula": "1 + age + age^2 + sex + TIV + sex*age + sex*age^2 + site dummies",
    }
    return corrected, audit


def merge_prediction(manifest_cohort: pd.DataFrame, prediction_path: Path, prefix: str) -> pd.DataFrame:
    pred = pd.read_csv(prediction_path, low_memory=False)
    pred["ID"] = normalize_id(pred["ID"])
    keep = [c for c in ["ID", "BAG", "age_pred", "group_source"] if c in pred.columns]
    pred = pred[keep].copy()
    pred = pred.rename(columns={
        "BAG": f"{prefix}_raw_BAG",
        "age_pred": f"{prefix}_age_prediction",
        "group_source": f"{prefix}_group_source",
    })
    out = manifest_cohort.merge(pred, on="ID", how="left", validate="one_to_one")
    if out[f"{prefix}_raw_BAG"].isna().any():
        n = int(out[f"{prefix}_raw_BAG"].isna().sum())
        raise RuntimeError(f"{prefix}: {n} manifest participants lack fresh predictions")
    return out


def process_ukb_nako(manifest_cohort: pd.DataFrame, healthy_path: Path, dnm_path: Path, cohort: str):
    d = merge_prediction(manifest_cohort, healthy_path, "healthy_CNM")
    d = merge_prediction(d, dnm_path, "fresh_DNM")
    fit = d[d["original_group"].astype(str).eq("HEALTHY")].copy()
    d["healthy_CNM_BAG_corrected"], a_audit = fit_stage1(fit, d, "healthy_CNM_raw_BAG")
    d["fresh_DNM_BAG_corrected"], b_audit = fit_stage1(fit, d, "fresh_DNM_raw_BAG")
    delta = d["fresh_DNM_BAG_corrected"].to_numpy(float) - pd.to_numeric(d["DNM_BAG_corrected"], errors="coerce").to_numpy(float)
    qc = {
        "cohort": cohort,
        "stage1_source": "manifest original_group == HEALTHY",
        "healthy_CNM_stage1": a_audit,
        "fresh_DNM_stage1": b_audit,
        "fresh_DNM_vs_frozen_max_abs_difference_years": float(np.nanmax(np.abs(delta))),
        "fresh_DNM_vs_frozen_mean_abs_difference_years": float(np.nanmean(np.abs(delta))),
        "fresh_DNM_vs_frozen_correlation": float(np.corrcoef(d["fresh_DNM_BAG_corrected"], d["DNM_BAG_corrected"])[0, 1]),
    }
    return d, qc


def process_for(manifest_cohort: pd.DataFrame, healthy_path: Path, dnm_path: Path, covariate_path: Path):
    # Use the full prediction exports: the original Stage-1 healthy fit includes
    # participants who are not in the final evaluation manifest.
    hp = pd.read_csv(healthy_path, low_memory=False)
    bp = pd.read_csv(dnm_path, low_memory=False)
    cov = pd.read_csv(covariate_path, low_memory=False)
    for frame in (hp, bp, cov):
        frame["ID"] = normalize_id(frame["ID"])

    # Stage-1 fit inputs: original HEALTHY_CSV rows.
    h_all = hp[["ID", "BAG", "age_pred", "group_source"]].merge(
        cov[["ID", "age", "sex", "site", "TIV"]], on="ID", how="left"
    )
    b_all = bp[["ID", "BAG", "age_pred", "group_source"]].merge(
        cov[["ID", "age", "sex", "site", "TIV"]], on="ID", how="left"
    )
    h_all = h_all.rename(columns={"sex": "sex_numeric"})
    b_all = b_all.rename(columns={"sex": "sex_numeric"})
    h_fit = h_all[h_all["group_source"].astype(str).eq("HEALTHY_CSV")].copy()
    b_fit = b_all[b_all["group_source"].astype(str).eq("HEALTHY_CSV")].copy()
    h_fit = h_fit[pd.to_numeric(h_fit["sex_numeric"], errors="coerce").isin([1, 2])].copy()
    b_fit = b_fit[pd.to_numeric(b_fit["sex_numeric"], errors="coerce").isin([1, 2])].copy()

    # Apply to the manifest rows, using manifest covariates.
    d = manifest_cohort.copy()
    hsmall = hp[["ID", "BAG", "age_pred"]].rename(columns={"BAG": "healthy_CNM_raw_BAG", "age_pred": "healthy_CNM_age_prediction"})
    bsmall = bp[["ID", "BAG", "age_pred"]].rename(columns={"BAG": "fresh_DNM_raw_BAG", "age_pred": "fresh_DNM_age_prediction"})
    d = d.merge(hsmall, on="ID", how="left", validate="one_to_one")
    d = d.merge(bsmall, on="ID", how="left", validate="one_to_one")
    if d[["healthy_CNM_raw_BAG", "fresh_DNM_raw_BAG"]].isna().any().any():
        raise RuntimeError("FOR2107 final manifest has missing fresh prediction rows")

    h_fit_for_design = h_fit[["ID", "age", "sex_numeric", "site", "TIV", "BAG"]].rename(columns={"BAG": "healthy_CNM_raw_BAG"})
    b_fit_for_design = b_fit[["ID", "age", "sex_numeric", "site", "TIV", "BAG"]].rename(columns={"BAG": "fresh_DNM_raw_BAG"})
    d["healthy_CNM_BAG_corrected"], a_audit = fit_stage1(h_fit_for_design, d, "healthy_CNM_raw_BAG")
    d["fresh_DNM_BAG_corrected"], b_audit = fit_stage1(b_fit_for_design, d, "fresh_DNM_raw_BAG")
    delta = d["fresh_DNM_BAG_corrected"].to_numpy(float) - pd.to_numeric(d["DNM_BAG_corrected"], errors="coerce").to_numpy(float)
    qc = {
        "cohort": "FOR2107",
        "stage1_source": "fresh prediction group_source == HEALTHY_CSV + covariate_FOR_merged.csv; invalid sex rows excluded",
        "healthy_CNM_stage1": a_audit,
        "fresh_DNM_stage1": b_audit,
        "fresh_prediction_original_healthy_rows": int((hp["group_source"].astype(str) == "HEALTHY_CSV").sum()),
        "healthy_stage1_valid_rows_expected": 416,
        "fresh_DNM_vs_frozen_max_abs_difference_years": float(np.nanmax(np.abs(delta))),
        "fresh_DNM_vs_frozen_mean_abs_difference_years": float(np.nanmean(np.abs(delta))),
        "fresh_DNM_vs_frozen_correlation": float(np.corrcoef(d["fresh_DNM_BAG_corrected"], d["DNM_BAG_corrected"])[0, 1]),
    }
    return d, qc


def full_cnm_check(d: pd.DataFrame, cohort: str, full_path: Path, covariate_path: Path):
    """Rebuild Full-CNM Stage-1 BAG from its prediction export and compare with the frozen values.

    Uses the same fit sample and formula as for DNM. The frozen Full-CNM BAG in
    the manifest is still the one used for analysis; this adds a check only.
    """
    fp = pd.read_csv(full_path, low_memory=False)
    fp["ID"] = normalize_id(fp["ID"])
    small = fp[["ID", "BAG"]].rename(columns={"BAG": "fresh_full_CNM_raw_BAG"})
    d = d.merge(small, on="ID", how="left", validate="one_to_one")
    if d["fresh_full_CNM_raw_BAG"].isna().any():
        n = int(d["fresh_full_CNM_raw_BAG"].isna().sum())
        raise RuntimeError(f"{cohort}: {n} manifest participants lack Full-CNM predictions")
    if cohort == "FOR2107":
        cov = pd.read_csv(covariate_path, low_memory=False)
        cov["ID"] = normalize_id(cov["ID"])
        fit = fp[["ID", "BAG", "group_source"]].merge(cov[["ID", "age", "sex", "site", "TIV"]], on="ID", how="left")
        fit = fit[fit["group_source"].astype(str).eq("HEALTHY_CSV")]
        fit = fit.rename(columns={"sex": "sex_numeric", "BAG": "fresh_full_CNM_raw_BAG"})
        fit = fit[pd.to_numeric(fit["sex_numeric"], errors="coerce").isin([1, 2])].copy()
    else:
        fit = d[d["original_group"].astype(str).eq("HEALTHY")].copy()
    corrected, audit = fit_stage1(fit, d, "fresh_full_CNM_raw_BAG")
    d["fresh_full_CNM_BAG_corrected"] = corrected
    delta = corrected - pd.to_numeric(d["CNM_BAG_corrected"], errors="coerce").to_numpy(float)
    qc = {
        "fresh_full_CNM_stage1": audit,
        "fresh_full_CNM_vs_frozen_max_abs_difference_years": float(np.nanmax(np.abs(delta))),
        "fresh_full_CNM_vs_frozen_mean_abs_difference_years": float(np.nanmean(np.abs(delta))),
        "fresh_full_CNM_vs_frozen_correlation": float(np.corrcoef(corrected, pd.to_numeric(d["CNM_BAG_corrected"], errors="coerce"))[0, 1]),
    }
    return d, qc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--healthy-ukb", type=Path, required=True)
    parser.add_argument("--healthy-nako", type=Path, required=True)
    parser.add_argument("--healthy-for", dest="healthy_for", type=Path, required=True)
    parser.add_argument("--dnm-ukb", type=Path, required=True)
    parser.add_argument("--dnm-nako", type=Path, required=True)
    parser.add_argument("--dnm-for", dest="dnm_for", type=Path, required=True)
    parser.add_argument("--full-ukb", type=Path, default=None, help="Full-CNM prediction export (optional check)")
    parser.add_argument("--full-nako", type=Path, default=None, help="Full-CNM prediction export (optional check)")
    parser.add_argument("--full-for", dest="full_for", type=Path, default=None, help="Full-CNM prediction export (optional check)")
    parser.add_argument("--for-covariates", type=Path, required=True)
    parser.add_argument("--out-frame", type=Path, required=True)
    parser.add_argument("--out-qc", type=Path, required=True)
    parser.add_argument("--max-dnm-qc-error", type=float, default=1e-3)
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest, low_memory=False)
    manifest["ID"] = normalize_id(manifest["ID"])
    for column in BOOL_COLS:
        if column in manifest.columns:
            manifest[column] = as_bool(manifest[column])
    if manifest.duplicated(["cohort", "ID"]).any():
        raise RuntimeError("Duplicate cohort-ID rows in frozen manifest")

    pred_paths = {
        "UKB": (args.healthy_ukb, args.dnm_ukb),
        "NAKO": (args.healthy_nako, args.dnm_nako),
        "FOR2107": (args.healthy_for, args.dnm_for),
    }
    frames = []
    qc_rows = []
    for cohort in COHORTS:
        sub = manifest[manifest["cohort"].eq(cohort)].copy()
        if cohort in {"UKB", "NAKO"}:
            out, qc = process_ukb_nako(sub, *pred_paths[cohort], cohort)
        else:
            out, qc = process_for(sub, *pred_paths[cohort], args.for_covariates)
        if qc["fresh_DNM_vs_frozen_max_abs_difference_years"] > args.max_dnm_qc_error:
            raise RuntimeError(
                f"{cohort}: fresh DNM Stage-1 reconstruction differs from frozen BAG by "
                f"{qc['fresh_DNM_vs_frozen_max_abs_difference_years']:.6g} y; aborting"
            )
        full_path = {"UKB": args.full_ukb, "NAKO": args.full_nako, "FOR2107": args.full_for}[cohort]
        if full_path is not None:
            out, full_qc = full_cnm_check(out, cohort, full_path, args.for_covariates)
            qc.update(full_qc)
        frames.append(out)
        qc_rows.append(qc)

    frame = pd.concat(frames, ignore_index=True)
    frame["full_CNM_BAG_corrected"] = pd.to_numeric(frame["CNM_BAG_corrected"], errors="coerce")
    frame["frozen_DNM_BAG_corrected"] = pd.to_numeric(frame["DNM_BAG_corrected"], errors="coerce")
    frame["full_CNM_age_prediction"] = pd.to_numeric(frame["CNM_age_prediction"], errors="coerce")
    frame["frozen_DNM_age_prediction"] = pd.to_numeric(frame["DNM_age_prediction"], errors="coerce")

    args.out_frame.parent.mkdir(parents=True, exist_ok=True)
    args.out_qc.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out_frame, index=False)
    with args.out_qc.open("w", encoding="utf-8") as handle:
        json.dump({"stage1_qc": qc_rows, "analysis_frame_rows": int(len(frame))}, handle, indent=2)

    print(f"Saved private analysis frame: {args.out_frame} ({len(frame):,} rows)")
    print(f"Saved Stage-1 QC: {args.out_qc}")
    for row in qc_rows:
        print(
            row["cohort"],
            "fit_n=", row["healthy_CNM_stage1"]["fit_n_rows"],
            "DNM max |reconstructed-frozen|=", f"{row['fresh_DNM_vs_frozen_max_abs_difference_years']:.8f} y",
        )
        if "fresh_full_CNM_vs_frozen_max_abs_difference_years" in row:
            print(
                row["cohort"],
                "Full-CNM max |reconstructed-frozen|=",
                f"{row['fresh_full_CNM_vs_frozen_max_abs_difference_years']:.8f} y",
            )


if __name__ == "__main__":
    main()
