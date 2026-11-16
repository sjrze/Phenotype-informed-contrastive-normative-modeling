#!/usr/bin/env python3
"""
Primary analyses for Full CNM, healthy-only CNM and DNM.

Age prediction performance, threshold effects (Hedges g, bootstrap CIs,
permutation P), direct paired comparisons, standardized sensitivity analysis,
continuous Spearman associations and descriptive severity bins.

Direct comparisons use deltaBAG = BAG_CNM - BAG_DNM for each participant and
test the case-minus-reference difference in deltaBAG.

Input: the private frame from 01_prepare_three_model_analysis_frame.py.
Output: aggregate tables only.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SEED = 20260807
COHORTS = ("UKB", "NAKO", "FOR2107")
INSTRUMENTS = ("PHQ9", "GAD7", "AUDIT")
DISPLAY = {
    ("UKB", "PHQ9"): "PHQ-9", ("UKB", "GAD7"): "GAD-7", ("UKB", "AUDIT"): "Derived alcohol score",
    ("NAKO", "PHQ9"): "PHQ-9", ("NAKO", "GAD7"): "GAD-7", ("NAKO", "AUDIT"): "AUDIT-C",
    ("FOR2107", "PHQ9"): "BDI-II", ("FOR2107", "GAD7"): "STAI-S", ("FOR2107", "AUDIT"): "AUDIT",
}
THRESHOLD = {
    ("UKB", "PHQ9"): ">=10", ("UKB", "GAD7"): ">=10", ("UKB", "AUDIT"): ">=8",
    ("NAKO", "PHQ9"): ">=10", ("NAKO", "GAD7"): ">=10", ("NAKO", "AUDIT"): ">=8",
    ("FOR2107", "PHQ9"): ">=14", ("FOR2107", "GAD7"): ">=40", ("FOR2107", "AUDIT"): ">=8",
}
MODEL_BAG = {
    "Full_CNM": "full_CNM_BAG_corrected",
    "Healthy_only_CNM": "healthy_CNM_BAG_corrected",
    "DNM": "frozen_DNM_BAG_corrected",
}
MODEL_AGE = {
    "Full_CNM": "full_CNM_age_prediction",
    "Healthy_only_CNM": "healthy_CNM_age_prediction",
    "DNM": "frozen_DNM_age_prediction",
}


def bool_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False)
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def hedges_g(case, reference) -> float:
    x = np.asarray(case, float); y = np.asarray(reference, float)
    x = x[np.isfinite(x)]; y = y[np.isfinite(y)]
    if len(x) < 2 or len(y) < 2:
        return np.nan
    df = len(x) + len(y) - 2
    pooled = math.sqrt(((len(x)-1)*x.var(ddof=1) + (len(y)-1)*y.var(ddof=1)) / df)
    if pooled <= 0:
        return np.nan
    d = (x.mean() - y.mean()) / pooled
    correction = 1 - 3 / (4 * (len(x) + len(y)) - 9)
    return float(correction * d)


def bh_fdr(values) -> np.ndarray:
    p = np.asarray(values, float)
    out = np.full(len(p), np.nan)
    valid = np.isfinite(p)
    if not valid.any():
        return out
    ids = np.where(valid)[0]; pv = p[valid]
    order = np.argsort(pv); ranked = pv[order]
    q = np.minimum.accumulate((ranked * len(ranked) / np.arange(1, len(ranked)+1))[::-1])[::-1]
    tmp = np.empty(len(ranked)); tmp[order] = np.clip(q, 0, 1); out[ids] = tmp
    return out


def bootstrap_two_group(case, reference, n_boot, seed):
    x = np.asarray(case, float); y = np.asarray(reference, float)
    x = x[np.isfinite(x)]; y = y[np.isfinite(y)]
    if n_boot <= 0:
        return (np.nan, np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    gvals = np.empty(n_boot); diffs = np.empty(n_boot)
    for i in range(n_boot):
        bx = x[rng.integers(0, len(x), len(x))]
        by = y[rng.integers(0, len(y), len(y))]
        gvals[i] = hedges_g(bx, by)
        diffs[i] = bx.mean() - by.mean()
    return (
        float(np.quantile(gvals, .025)), float(np.quantile(gvals, .975)),
        float(np.quantile(diffs, .025)), float(np.quantile(diffs, .975)),
    )


def permutation_mean_difference(case, reference, n_perm, seed) -> float:
    x = np.asarray(case, float); y = np.asarray(reference, float)
    x = x[np.isfinite(x)]; y = y[np.isfinite(y)]
    pool = np.concatenate([x, y]); n_case = len(x); n_ref = len(y); total = pool.sum()
    observed = x.mean() - y.mean()
    rng = np.random.default_rng(seed); exceed = 0
    for _ in range(n_perm):
        selected = rng.choice(len(pool), n_case, replace=False)
        case_sum = pool[selected].sum()
        perm = case_sum/n_case - (total-case_sum)/n_ref
        exceed += abs(perm) >= abs(observed) - 1e-15
    return float((exceed + 1) / (n_perm + 1))


def age_metrics(age, pred):
    age = np.asarray(age, float); pred = np.asarray(pred, float)
    ok = np.isfinite(age) & np.isfinite(pred); age = age[ok]; pred = pred[ok]
    err = pred - age
    return {
        "n": int(len(age)), "MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err**2))),
        "pearson_r": float(stats.pearsonr(age, pred).statistic),
        "R2": float(1 - np.sum((age-pred)**2)/np.sum((age-age.mean())**2)),
        "bias": float(err.mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--permutations", type=int, default=10_000)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.frame, low_memory=False)
    for c in ["fixed_primary_healthy"] + [f"{i}_primary_case" for i in INSTRUMENTS] + [f"{i}_low_score_reference_eligible" for i in INSTRUMENTS]:
        if c in df: df[c] = bool_series(df[c])

    # Age prediction performance in the frozen healthy references.
    age_rows = []
    for cohort in COHORTS:
        sub = df[(df.cohort == cohort) & df.fixed_primary_healthy]
        for model, col in MODEL_AGE.items():
            age_rows.append({"cohort": cohort, "model": model, **age_metrics(sub.age, sub[col])})
    pd.DataFrame(age_rows).to_csv(args.out_dir / "Table_age_performance_three_models.csv", index=False)

    primary = []
    direct = []
    standardized = []
    contrast_index = 0
    for cohort in COHORTS:
        sub = df[df.cohort == cohort].copy()
        ref = sub.fixed_primary_healthy
        for inst in INSTRUMENTS:
            case = sub[f"{inst}_primary_case"]
            if int((case & ref).sum()) != 0:
                raise RuntimeError(f"{cohort}/{inst}: case-reference overlap")
            for mi, (model, col) in enumerate(MODEL_BAG.items()):
                x = pd.to_numeric(sub.loc[case, col], errors="coerce").dropna().to_numpy(float)
                y = pd.to_numeric(sub.loc[ref, col], errors="coerce").dropna().to_numpy(float)
                glo, ghi, dlo, dhi = bootstrap_two_group(x, y, args.bootstrap, SEED + 100_000 + contrast_index*100 + mi)
                pp = permutation_mean_difference(x, y, args.permutations, SEED + 200_000 + contrast_index*100 + mi)
                primary.append({
                    "cohort": cohort, "instrument_key": inst, "instrument": DISPLAY[(cohort, inst)],
                    "threshold": THRESHOLD[(cohort, inst)], "model": model,
                    "n_reference": len(y), "n_case": len(x),
                    "reference_mean": float(y.mean()), "case_mean": float(x.mean()),
                    "mean_difference_years": float(x.mean()-y.mean()),
                    "hedges_g": hedges_g(x, y), "g_ci_low": glo, "g_ci_high": ghi,
                    "difference_ci_low": dlo, "difference_ci_high": dhi, "permutation_p": pp,
                })

            # Participant-paired direct model comparisons.
            for ci, (comparison, cnm_col) in enumerate([
                ("Full_CNM_minus_DNM", MODEL_BAG["Full_CNM"]),
                ("Healthy_only_CNM_minus_DNM", MODEL_BAG["Healthy_only_CNM"]),
            ]):
                delta = pd.to_numeric(sub[cnm_col], errors="coerce") - pd.to_numeric(sub[MODEL_BAG["DNM"]], errors="coerce")
                x = delta[case].dropna().to_numpy(float); y = delta[ref].dropna().to_numpy(float)
                glo, ghi, dlo, dhi = bootstrap_two_group(x, y, args.bootstrap, SEED + 300_000 + contrast_index*100 + ci)
                pp = permutation_mean_difference(x, y, args.permutations, SEED + contrast_index + ci*10_000)
                direct.append({
                    "cohort": cohort, "instrument_key": inst, "instrument": DISPLAY[(cohort, inst)],
                    "threshold": THRESHOLD[(cohort, inst)], "comparison": comparison,
                    "n_reference": len(y), "n_case": len(x),
                    "delta_BAG_years": float(x.mean()-y.mean()), "delta_ci_low": dlo, "delta_ci_high": dhi,
                    "hedges_g_delta": hedges_g(x, y), "g_delta_ci_low": glo, "g_delta_ci_high": ghi,
                    "permutation_p": pp,
                })

                if cohort in {"UKB", "NAKO"}:
                    # Standardize each model's BAG to its healthy-reference mean and SD.
                    ref_cnm = pd.to_numeric(sub.loc[ref, cnm_col], errors="coerce")
                    ref_dnm = pd.to_numeric(sub.loc[ref, MODEL_BAG["DNM"]], errors="coerce")
                    zc = (pd.to_numeric(sub[cnm_col], errors="coerce") - ref_cnm.mean()) / ref_cnm.std(ddof=1)
                    zd = (pd.to_numeric(sub[MODEL_BAG["DNM"]], errors="coerce") - ref_dnm.mean()) / ref_dnm.std(ddof=1)
                    dz = zc - zd
                    zx = dz[case].dropna().to_numpy(float); zy = dz[ref].dropna().to_numpy(float)
                    _, _, zlo, zhi = bootstrap_two_group(zx, zy, args.bootstrap, SEED + 400_000 + contrast_index*100 + ci)
                    zp = permutation_mean_difference(zx, zy, args.permutations, SEED + 500_000 + contrast_index*100 + ci)
                    standardized.append({
                        "cohort": cohort, "instrument_key": inst, "instrument": DISPLAY[(cohort, inst)],
                        "comparison": comparison, "n_reference": len(zy), "n_case": len(zx),
                        "delta_z": float(zx.mean()-zy.mean()), "delta_z_ci_low": zlo, "delta_z_ci_high": zhi,
                        "hedges_g_delta_z": hedges_g(zx, zy), "permutation_p": zp,
                    })
            contrast_index += 1

    primary_df = pd.DataFrame(primary)
    direct_df = pd.DataFrame(direct)
    standardized_df = pd.DataFrame(standardized)
    # FDR: within model, six population contrasts and separately three FOR transfer contrasts.
    primary_df["permutation_q_BH"] = np.nan
    for model in MODEL_BAG:
        for family_cohorts in [("UKB", "NAKO"), ("FOR2107",)]:
            idx = primary_df.index[(primary_df.model == model) & primary_df.cohort.isin(family_cohorts)]
            primary_df.loc[idx, "permutation_q_BH"] = bh_fdr(primary_df.loc[idx, "permutation_p"])
    direct_df["permutation_q_BH"] = np.nan
    for comparison in direct_df.comparison.unique():
        for family_cohorts in [("UKB", "NAKO"), ("FOR2107",)]:
            idx = direct_df.index[(direct_df.comparison == comparison) & direct_df.cohort.isin(family_cohorts)]
            direct_df.loc[idx, "permutation_q_BH"] = bh_fdr(direct_df.loc[idx, "permutation_p"])
    standardized_df["permutation_q_BH"] = np.nan
    for comparison in standardized_df.comparison.unique():
        idx = standardized_df.index[standardized_df.comparison == comparison]
        standardized_df.loc[idx, "permutation_q_BH"] = bh_fdr(standardized_df.loc[idx, "permutation_p"])

    primary_df.to_csv(args.out_dir / "Table_primary_threshold_three_models.csv", index=False)
    direct_df.to_csv(args.out_dir / "Table_direct_model_by_group.csv", index=False)
    standardized_df.to_csv(args.out_dir / "Table_standardized_direct_sensitivity.csv", index=False)

    # Continuous score associations (unadjusted Spearman).
    continuous = []
    for cohort in COHORTS:
        sub = df[df.cohort == cohort]
        for inst in INSTRUMENTS:
            score = pd.to_numeric(sub[f"{inst}_score"], errors="coerce")
            for model, col in MODEL_BAG.items():
                bag = pd.to_numeric(sub[col], errors="coerce")
                ok = score.notna() & bag.notna()
                if ok.sum() < 10: continue
                sr = stats.spearmanr(score[ok], bag[ok])
                continuous.append({"cohort": cohort, "instrument_key": inst, "instrument": DISPLAY[(cohort, inst)],
                                   "model": model, "n": int(ok.sum()), "spearman_rho": float(sr.statistic), "p": float(sr.pvalue)})
    cont = pd.DataFrame(continuous); cont["q_BH"] = np.nan
    # Six UKB/NAKO tests and three FOR2107 tests form separate
    # FDR families within each model.
    for model in MODEL_BAG:
        for family_cohorts in [("UKB", "NAKO"), ("FOR2107",)]:
            idx = cont.index[(cont.model == model) & cont.cohort.isin(family_cohorts)]
            cont.loc[idx, "q_BH"] = bh_fdr(cont.loc[idx, "p"])
    cont.to_csv(args.out_dir / "Table_continuous_spearman_three_models.csv", index=False)

    # Severity bins: each non-reference bin vs its instrument-specific low-score frozen-healthy subset.
    severity = []
    for cohort in COHORTS:
        sub = df[df.cohort == cohort].copy()
        for inst in INSTRUMENTS:
            low = sub[f"{inst}_low_score_reference_eligible"]
            sev = sub[f"{inst}_severity_bin"].fillna("").astype(str)
            labels = [x for x in sev.unique() if x and x.lower() != "nan"]
            for label in labels:
                binmask = sev.eq(label) & ~sub.fixed_primary_healthy
                # Do not duplicate the low-score reference as a case bin.
                if binmask.sum() == 0: continue
                for model, col in MODEL_BAG.items():
                    x = pd.to_numeric(sub.loc[binmask, col], errors="coerce").dropna().to_numpy(float)
                    y = pd.to_numeric(sub.loc[low, col], errors="coerce").dropna().to_numpy(float)
                    if len(x) < 2 or len(y) < 2: continue
                    severity.append({"cohort": cohort, "instrument_key": inst, "instrument": DISPLAY[(cohort, inst)],
                                     "severity_bin": label, "model": model, "n_reference": len(y), "n_bin": len(x),
                                     "reference_case_overlap": int((low & binmask).sum()),
                                     "mean_difference_years": float(x.mean()-y.mean()), "hedges_g": hedges_g(x, y)})
    pd.DataFrame(severity).to_csv(args.out_dir / "Table_severity_descriptive_three_models.csv", index=False)

    print("Saved aggregate tables to", args.out_dir)
    print("Primary rows:", len(primary_df), "Direct rows:", len(direct_df), "Continuous rows:", len(cont))


if __name__ == "__main__":
    main()
