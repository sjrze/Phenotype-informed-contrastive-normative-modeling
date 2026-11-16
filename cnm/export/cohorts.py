"""Cohort tables for UK Biobank, NAKO and FOR2107, with HEALTHY / PATIENT groups and
diagnosis-flag subsets."""

import os
import re
import glob
from typing import Dict, Optional, List, Tuple, Any

import numpy as np
import pandas as pd

from cnm.export.config import cfg


def sanitize_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s))


def safe_read_csv(fp: str) -> pd.DataFrame:
    if fp is None or not os.path.exists(fp):
        raise FileNotFoundError(fp)
    return pd.read_csv(fp)


def find_existing_dir(candidates: Tuple[str, ...]) -> str:
    for p in candidates:
        if os.path.isdir(p):
            if os.path.basename(p) == "models":
                return p
            mp = os.path.join(p, "models")
            if os.path.isdir(mp):
                return mp
    raise RuntimeError("Could not find a valid models directory.")


def normalize_id_series(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip()
    s = s.str.replace(r"\.0$", "", regex=True)
    return s


def get_id_series(df: pd.DataFrame, preferred: Optional[str] = "ID") -> pd.Series:
    if preferred is not None and preferred in df.columns:
        return normalize_id_series(df[preferred])
    for c in ["ID", "eid", "Participant ID", "participant_id", "subject_id"]:
        if c in df.columns:
            return normalize_id_series(df[c])
    return normalize_id_series(df.iloc[:, 0])


def normalize_numeric_col(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def extract_mri_df(dataset_name: str, mri_dir: str, pattern: str, id_regex: str) -> pd.DataFrame:
    files = glob.glob(os.path.join(mri_dir, pattern))
    print(f"\n[{dataset_name}] MRI search in: {mri_dir}")
    print(f"[{dataset_name}] Pattern      : {pattern}")
    print(f"[{dataset_name}] Files found  : {len(files)}")

    rx = re.compile(id_regex)
    rows = []
    failed = []

    for fp in files:
        fn = os.path.basename(fp)
        m = rx.search(fn)
        if m:
            rows.append({"ID": str(m.group(1)).strip(), "file_path": fp})
        else:
            failed.append(fn)

    if len(rows) == 0:
        raise RuntimeError(f"[{dataset_name}] No MRI filenames matched regex: {id_regex}")

    mri_df = pd.DataFrame(rows).drop_duplicates("ID")
    mri_df["ID"] = normalize_id_series(mri_df["ID"])

    print(f"[{dataset_name}] Matched MRI IDs   : {len(mri_df)}")
    print(f"[{dataset_name}] Regex failed files: {len(failed)}")
    if len(failed) > 0:
        print(f"[{dataset_name}] Example regex failures:", failed[:10])
    print(f"[{dataset_name}] Example MRI IDs:", mri_df['ID'].head(10).tolist())

    return mri_df


def normalize_bool_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.astype("boolean")

    if pd.api.types.is_numeric_dtype(s):
        vals = pd.to_numeric(s, errors="coerce")
        out = pd.Series(pd.NA, index=s.index, dtype="boolean")
        out.loc[vals == 1] = True
        out.loc[vals == 0] = False
        return out

    ss = s.astype(str).str.strip().str.lower()
    out = pd.Series(pd.NA, index=s.index, dtype="boolean")
    out.loc[ss.isin({"true", "1", "yes", "y", "t"})] = True
    out.loc[ss.isin({"false", "0", "no", "n", "f"})] = False
    return out


def infer_flag_columns(df: pd.DataFrame, extra_exclude: Optional[List[str]] = None, min_non_na: int = 10) -> List[str]:
    exclude = set(cfg.BASE_EXCLUDE_FLAG_COLS)
    if extra_exclude is not None:
        exclude.update(extra_exclude)

    flag_cols = []
    for c in df.columns:
        if c in exclude:
            continue
        b = normalize_bool_series(df[c])
        n_valid = int(b.notna().sum())
        uniq = set(pd.Series(b.dropna().astype(bool)).unique().tolist())
        if n_valid >= min_non_na and uniq.issubset({True, False}) and len(uniq) >= 1:
            flag_cols.append(c)
    return sorted(flag_cols)


def report_flag_prevalence(df: pd.DataFrame, flag_cols: List[str], dataset_name: str) -> pd.DataFrame:
    rows = []
    for col in flag_cols:
        b = normalize_bool_series(df[col])
        n_valid = int(b.notna().sum())
        n_case = int((b == True).sum())
        n_control = int((b == False).sum())
        prev = (n_case / n_valid) if n_valid > 0 else np.nan
        rows.append({
            "dataset": dataset_name,
            "flag": col,
            "n_valid": n_valid,
            "n_case": n_case,
            "n_control": n_control,
            "prevalence": prev,
        })

    if len(rows) == 0:
        rep = pd.DataFrame(columns=[
            "dataset", "flag", "n_valid", "n_case", "n_control", "prevalence"
        ])
    else:
        rep = (
            pd.DataFrame(rows)
            .sort_values(["n_case", "flag"], ascending=[False, True])
            .reset_index(drop=True)
        )

    print(f"\n[{dataset_name}] FLAG PREVALENCE")
    if len(rep) > 0:
        print(rep.to_string(index=False))
    else:
        print("No auto-detected diagnosis/flag columns.")
    return rep


def summarize_id_overlap(
    a: pd.Series,
    b: pd.Series,
    name_a: str,
    name_b: str,
    dataset_name: str,
    raise_on_overlap: bool = False
) -> pd.DataFrame:
    set_a = set(a.astype(str).tolist())
    set_b = set(b.astype(str).tolist())

    inter = set_a & set_b
    only_a = set_a - set_b
    only_b = set_b - set_a

    rep = pd.DataFrame([{
        "dataset": dataset_name,
        "group_a": name_a,
        "group_b": name_b,
        "n_a": len(set_a),
        "n_b": len(set_b),
        "n_overlap": len(inter),
        "n_only_a": len(only_a),
        "n_only_b": len(only_b),
        "example_overlap_ids": ",".join(sorted(list(inter))[:10]) if len(inter) > 0 else ""
    }])

    print(f"\n[{dataset_name}] OVERLAP CHECK: {name_a} vs {name_b}")
    print(rep.to_string(index=False))

    if raise_on_overlap and len(inter) > 0:
        raise RuntimeError(f"[{dataset_name}] overlap detected between {name_a} and {name_b}: n_overlap={len(inter)}")

    return rep


def print_basic_stats(df: pd.DataFrame, dataset_name: str, title: str):
    print(f"\n[{dataset_name}] {title}")
    print(f"rows       : {len(df)}")
    print(f"unique IDs : {df['ID'].astype(str).nunique()}")

    if "age" in df.columns and df["age"].notna().sum() > 0:
        print("Age stats:")
        print(df["age"].describe().to_string())

    if "sex" in df.columns and df["sex"].notna().sum() > 0:
        print("Sex counts:")
        print(df["sex"].value_counts(dropna=False).sort_index().to_string())

    if "site" in df.columns and df["site"].notna().sum() > 0:
        print("Site counts:")
        print(df["site"].value_counts(dropna=False).sort_index().to_string())

    if "cohort_status" in df.columns and df["cohort_status"].notna().sum() > 0:
        print("cohort_status counts:")
        print(df["cohort_status"].astype(str).str.strip().str.lower().value_counts(dropna=False).to_string())


def save_subset_diagnostics(subsets: Dict[str, pd.DataFrame], dataset_name: str):
    rows = []
    for subset_name, df_sub in subsets.items():
        row = {
            "dataset": dataset_name,
            "subset": subset_name,
            "n_rows": int(len(df_sub)),
            "unique_ids": int(df_sub["ID"].astype(str).nunique())
        }
        if "age" in df_sub.columns and df_sub["age"].notna().sum() > 0:
            row["age_mean"] = float(df_sub["age"].mean())
            row["age_std"] = float(df_sub["age"].std(ddof=1)) if df_sub["age"].notna().sum() > 1 else 0.0
            row["age_min"] = float(df_sub["age"].min())
            row["age_max"] = float(df_sub["age"].max())
        else:
            row["age_mean"] = np.nan
            row["age_std"] = np.nan
            row["age_min"] = np.nan
            row["age_max"] = np.nan
        rows.append(row)

    rep = pd.DataFrame(rows)
    fp = os.path.join(cfg.OUT_DIR, "dataset_reports", f"{sanitize_name(dataset_name)}__subset_diagnostics.csv")
    rep.to_csv(fp, index=False)
    print("Saved:", fp)
    return rep


def prepare_common_all_df(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    out = df.copy()
    out["ID"] = get_id_series(out, "ID")
    if "age" in out.columns:
        out["age"] = normalize_numeric_col(out["age"])
    if "sex" in out.columns:
        out["sex"] = normalize_numeric_col(out["sex"])
    if "site" in out.columns:
        out["site"] = normalize_numeric_col(out["site"])
    out["dataset"] = dataset_name
    return out


def build_ukb() -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dataset_name = "UKB"

    labels = safe_read_csv(cfg.UKB_LABELS_CSV)
    labels["ID"] = get_id_series(labels, "ID")
    if "age" in labels.columns:
        labels["age"] = normalize_numeric_col(labels["age"])
    if "sex" in labels.columns:
        labels["sex"] = normalize_numeric_col(labels["sex"])
    if "site" in labels.columns:
        labels["site"] = normalize_numeric_col(labels["site"])

    healthy_file = safe_read_csv(cfg.UKB_HEALTHY_IDS_CSV)
    healthy_file["ID"] = get_id_series(healthy_file, "ID")

    print(f"\n{'='*100}")
    print("BUILDING UKB")
    print(f"{'='*100}")
    print(f"[UKB] Raw labels rows        : {len(labels)}")
    print(f"[UKB] Raw labels unique IDs  : {labels['ID'].nunique()}")
    print(f"[UKB] Raw healthy rows       : {len(healthy_file)}")
    print(f"[UKB] Raw healthy unique IDs : {healthy_file['ID'].nunique()}")

    mri_df = extract_mri_df(dataset_name, cfg.UKB_MRI_DIR, cfg.UKB_MRI_PATTERN, cfg.UKB_ID_REGEX)

    all_df = labels.merge(mri_df, on="ID", how="inner").copy()
    all_df["dataset"] = dataset_name
    all_df["group_source"] = "ALL"
    all_df["age_bin"] = (all_df["age"] // cfg.AGE_BIN_WIDTH).astype("Int64") * cfg.AGE_BIN_WIDTH

    all_ids = set(all_df["ID"].astype(str).tolist())
    healthy_ids_file = set(healthy_file["ID"].astype(str).tolist())

    # HEALTHY: IDs from the healthy file that are present in the merged table
    healthy_ids = healthy_ids_file & all_ids

    # PATIENT: all remaining participants
    patient_ids = all_ids - healthy_ids

    healthy_df = all_df[all_df["ID"].astype(str).isin(healthy_ids)].copy()
    healthy_df["group_source"] = "HEALTHY_FILE"

    patient_df = all_df[all_df["ID"].astype(str).isin(patient_ids)].copy()
    patient_df["group_source"] = "ALL_MINUS_HEALTHY"

    print(f"[UKB] Merged ALL rows         : {len(all_df)}")
    print(f"[UKB] Merged ALL unique IDs   : {all_df['ID'].nunique()}")
    print(f"[UKB] HEALTHY within ALL      : {len(healthy_ids)}")
    print(f"[UKB] PATIENT within ALL      : {len(patient_ids)}")

    print_basic_stats(all_df, dataset_name, "ALL merged")
    print_basic_stats(healthy_df, dataset_name, "HEALTHY merged (explicit file only)")
    print_basic_stats(patient_df, dataset_name, "PATIENT merged (ALL minus HEALTHY)")

    overlap_df = summarize_id_overlap(
        healthy_df["ID"].astype(str),
        patient_df["ID"].astype(str),
        "HEALTHY", "PATIENT", dataset_name,
        raise_on_overlap=cfg.RAISE_ON_HEALTHY_PATIENT_OVERLAP
    )

    audit_df = pd.DataFrame([
        {"dataset": dataset_name, "group": "ALL", "n": int(len(all_df)), "unique_ids": int(all_df["ID"].nunique())},
        {"dataset": dataset_name, "group": "HEALTHY", "n": int(len(healthy_df)), "unique_ids": int(healthy_df["ID"].nunique())},
        {"dataset": dataset_name, "group": "PATIENT", "n": int(len(patient_df)), "unique_ids": int(patient_df["ID"].nunique())},
    ])

    subsets = {
        "UKB__ALL": all_df,
        "UKB__HEALTHY": healthy_df,
        "UKB__PATIENT": patient_df,
    }

    prev_df = pd.DataFrame()
    if cfg.INCLUDE_DIAGNOSIS_SUBSETS:
        flag_cols = infer_flag_columns(
            all_df,
            extra_exclude=list(cfg.UKB_EXCLUDE_FLAG_COLS),
            min_non_na=cfg.AUTO_FLAG_MIN_NON_NA
        )
        prev_df = report_flag_prevalence(all_df, flag_cols, dataset_name)
        for col in flag_cols:
            b = normalize_bool_series(all_df[col])
            case_df = all_df[b.fillna(False)].copy()
            ctrl_df = all_df[(b == False)].copy()
            if len(case_df) > 0:
                subsets[f"UKB__{col}__CASE"] = case_df
            if len(ctrl_df) > 0:
                subsets[f"UKB__{col}__CONTROL"] = ctrl_df

    return all_df, subsets, audit_df, overlap_df, prev_df


def build_nako() -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dataset_name = "NAKO"

    labels = safe_read_csv(cfg.NAKO_LABELS_CSV)
    labels["ID"] = get_id_series(labels, "ID")
    labels["age"] = normalize_numeric_col(labels["basis_age"]) if "basis_age" in labels.columns else np.nan
    labels["sex"] = normalize_numeric_col(labels["basis_sex"]) if "basis_sex" in labels.columns else np.nan
    labels["site"] = np.nan
    labels["cohort_status"] = labels["cohort_status"].astype(str).str.strip().str.lower()

    print(f"\n{'='*100}")
    print("BUILDING NAKO")
    print(f"{'='*100}")
    print(f"[NAKO] Raw labels rows        : {len(labels)}")
    print(f"[NAKO] Raw labels unique IDs  : {labels['ID'].nunique()}")
    print("\n[NAKO] RAW cohort_status counts")
    print(labels["cohort_status"].value_counts(dropna=False).to_string())

    healthy_raw = set(labels.loc[labels["cohort_status"].eq("healthy"), "ID"].astype(str).tolist())
    patient_raw = set(labels.loc[labels["cohort_status"].eq("patient"), "ID"].astype(str).tolist())
    print(f"[NAKO] healthy raw n          : {len(healthy_raw)}")
    print(f"[NAKO] patient raw n          : {len(patient_raw)}")

    mri_df = extract_mri_df(dataset_name, cfg.NAKO_MRI_DIR, cfg.NAKO_MRI_PATTERN, cfg.NAKO_ID_REGEX)
    mri_ids = set(mri_df["ID"].astype(str).tolist())

    print(f"[NAKO] healthy ∩ MRI          : {len(healthy_raw & mri_ids)}")
    print(f"[NAKO] patient ∩ MRI          : {len(patient_raw & mri_ids)}")
    print(f"[NAKO] healthy without MRI    : {len(healthy_raw - mri_ids)}")
    print(f"[NAKO] patient without MRI    : {len(patient_raw - mri_ids)}")
    print(f"[NAKO] example healthy missing: {sorted(list(healthy_raw - mri_ids))[:20]}")

    all_df = labels.merge(mri_df, on="ID", how="inner").copy()
    all_df["dataset"] = dataset_name
    all_df["group_source"] = "ALL"
    all_df["age_bin"] = (all_df["age"] // cfg.AGE_BIN_WIDTH).astype("Int64") * cfg.AGE_BIN_WIDTH

    print("\n[NAKO] MERGED cohort_status counts")
    print(all_df["cohort_status"].value_counts(dropna=False).to_string())

    healthy_df = all_df[all_df["cohort_status"].eq("healthy")].copy()
    healthy_df["group_source"] = "COHORT_STATUS_HEALTHY"

    patient_df = all_df[all_df["cohort_status"].eq("patient")].copy()
    patient_df["group_source"] = "COHORT_STATUS_PATIENT"

    print_basic_stats(all_df, dataset_name, "ALL merged")
    print_basic_stats(healthy_df, dataset_name, "HEALTHY merged")
    print_basic_stats(patient_df, dataset_name, "PATIENT merged")

    overlap_df = summarize_id_overlap(
        healthy_df["ID"].astype(str),
        patient_df["ID"].astype(str),
        "HEALTHY", "PATIENT", dataset_name,
        raise_on_overlap=cfg.RAISE_ON_HEALTHY_PATIENT_OVERLAP
    )

    audit_df = pd.DataFrame([
        {"dataset": dataset_name, "group": "ALL", "n": int(len(all_df)), "unique_ids": int(all_df["ID"].nunique())},
        {"dataset": dataset_name, "group": "HEALTHY", "n": int(len(healthy_df)), "unique_ids": int(healthy_df["ID"].nunique())},
        {"dataset": dataset_name, "group": "PATIENT", "n": int(len(patient_df)), "unique_ids": int(patient_df["ID"].nunique())},
    ])

    subsets = {
        "NAKO__ALL": all_df,
        "NAKO__HEALTHY": healthy_df,
        "NAKO__PATIENT": patient_df,
    }

    prev_df = pd.DataFrame()
    if cfg.INCLUDE_DIAGNOSIS_SUBSETS:
        flag_cols = infer_flag_columns(all_df, extra_exclude=list(cfg.NAKO_EXCLUDE_FLAG_COLS), min_non_na=cfg.AUTO_FLAG_MIN_NON_NA)
        prev_df = report_flag_prevalence(all_df, flag_cols, dataset_name)
        for col in flag_cols:
            b = normalize_bool_series(all_df[col])
            case_df = all_df[b.fillna(False)].copy()
            ctrl_df = all_df[(b == False)].copy()
            if len(case_df) > 0:
                subsets[f"NAKO__{col}__CASE"] = case_df
            if len(ctrl_df) > 0:
                subsets[f"NAKO__{col}__CONTROL"] = ctrl_df

    return all_df, subsets, audit_df, overlap_df, prev_df


def harmonize_for_df(df: pd.DataFrame, source_name: str) -> pd.DataFrame:
    out = df.copy()
    out["ID"] = get_id_series(out, "ID")
    out["age"] = normalize_numeric_col(out["age"]) if "age" in out.columns else np.nan
    out["sex"] = normalize_numeric_col(out["sex"]) if "sex" in out.columns else np.nan
    out["site"] = normalize_numeric_col(out["site"]) if "site" in out.columns else np.nan
    out["cohort_status"] = out["Healthy_ID"].astype(str).str.strip().str.lower() if "Healthy_ID" in out.columns else source_name.lower()
    out["source_csv"] = source_name
    return out


def build_for() -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dataset_name = "FOR2107"

    healthy_raw_df = harmonize_for_df(safe_read_csv(cfg.FOR_HEALTHY_CSV), "HEALTHY_CSV")
    patient_raw_df = harmonize_for_df(safe_read_csv(cfg.FOR_PATIENT_CSV), "PATIENT_CSV")

    print(f"\n{'='*100}")
    print("BUILDING FOR2107")
    print(f"{'='*100}")
    print(f"[FOR2107] Healthy raw rows       : {len(healthy_raw_df)}")
    print(f"[FOR2107] Healthy raw unique IDs : {healthy_raw_df['ID'].nunique()}")
    print(f"[FOR2107] Patient raw rows       : {len(patient_raw_df)}")
    print(f"[FOR2107] Patient raw unique IDs : {patient_raw_df['ID'].nunique()}")

    mri_df = extract_mri_df(dataset_name, cfg.FOR_MRI_DIR, cfg.FOR_MRI_PATTERN, cfg.FOR_ID_REGEX)
    mri_ids = set(mri_df["ID"].astype(str).tolist())

    healthy_raw_ids = set(healthy_raw_df["ID"].astype(str).tolist())
    patient_raw_ids = set(patient_raw_df["ID"].astype(str).tolist())

    print(f"[FOR2107] healthy ∩ MRI          : {len(healthy_raw_ids & mri_ids)}")
    print(f"[FOR2107] patient ∩ MRI          : {len(patient_raw_ids & mri_ids)}")

    healthy_df = healthy_raw_df.merge(mri_df, on="ID", how="inner").copy()
    healthy_df["dataset"] = dataset_name
    healthy_df["group_source"] = "HEALTHY_CSV"
    healthy_df["age_bin"] = (healthy_df["age"] // cfg.AGE_BIN_WIDTH).astype("Int64") * cfg.AGE_BIN_WIDTH

    patient_df = patient_raw_df.merge(mri_df, on="ID", how="inner").copy()
    patient_df["dataset"] = dataset_name
    patient_df["group_source"] = "PATIENT_CSV"
    patient_df["age_bin"] = (patient_df["age"] // cfg.AGE_BIN_WIDTH).astype("Int64") * cfg.AGE_BIN_WIDTH

    overlap_df = summarize_id_overlap(
        healthy_df["ID"].astype(str),
        patient_df["ID"].astype(str),
        "HEALTHY", "PATIENT", dataset_name,
        raise_on_overlap=cfg.RAISE_ON_HEALTHY_PATIENT_OVERLAP
    )

    all_df = pd.concat([healthy_df, patient_df], axis=0, ignore_index=True).copy()
    all_df["dataset"] = dataset_name

    print_basic_stats(all_df, dataset_name, "ALL merged")
    print_basic_stats(healthy_df, dataset_name, "HEALTHY merged")
    print_basic_stats(patient_df, dataset_name, "PATIENT merged")

    audit_df = pd.DataFrame([
        {"dataset": dataset_name, "group": "ALL", "n": int(len(all_df)), "unique_ids": int(all_df["ID"].nunique())},
        {"dataset": dataset_name, "group": "HEALTHY", "n": int(len(healthy_df)), "unique_ids": int(healthy_df["ID"].nunique())},
        {"dataset": dataset_name, "group": "PATIENT", "n": int(len(patient_df)), "unique_ids": int(patient_df["ID"].nunique())},
    ])

    subsets = {
        "FOR2107__ALL": all_df,
        "FOR2107__HEALTHY": healthy_df,
        "FOR2107__PATIENT": patient_df,
    }

    prev_df = pd.DataFrame()
    if cfg.INCLUDE_DIAGNOSIS_SUBSETS:
        flag_cols = infer_flag_columns(all_df, extra_exclude=list(cfg.FOR_EXCLUDE_FLAG_COLS), min_non_na=cfg.AUTO_FLAG_MIN_NON_NA)
        prev_df = report_flag_prevalence(all_df, flag_cols, dataset_name)
        for col in flag_cols:
            b = normalize_bool_series(all_df[col])
            case_df = all_df[b.fillna(False)].copy()
            ctrl_df = all_df[(b == False)].copy()
            if len(case_df) > 0:
                subsets[f"FOR2107__{col}__CASE"] = case_df
            if len(ctrl_df) > 0:
                subsets[f"FOR2107__{col}__CONTROL"] = ctrl_df

    return all_df, subsets, audit_df, overlap_df, prev_df


def build_all_datasets_and_subsets():
    all_datasets: Dict[str, pd.DataFrame] = {}
    all_subsets: Dict[str, pd.DataFrame] = {}
    all_group_audits: List[pd.DataFrame] = []
    all_overlap_audits: List[pd.DataFrame] = []
    all_prev_tables: List[pd.DataFrame] = []
    merge_audit_rows: List[Dict[str, Any]] = []

    builders = {
        "UKB": build_ukb,
        "NAKO": build_nako,
        "FOR2107": build_for,
    }

    for name in ["UKB", "NAKO", "FOR2107"]:
        all_df, subsets, audit_df, overlap_df, prev_df = builders[name]()

        all_datasets[name] = all_df
        all_subsets.update(subsets)
        all_group_audits.append(audit_df)
        all_overlap_audits.append(overlap_df)
        if len(prev_df) > 0:
            all_prev_tables.append(prev_df)

        merge_audit_rows.append({
            "dataset": name,
            "all_rows": int(len(all_df)),
            "all_unique_ids": int(all_df["ID"].astype(str).nunique())
        })

        save_subset_diagnostics(subsets, name)

    audit_all_df = pd.concat(all_group_audits, axis=0, ignore_index=True)
    overlap_all_df = pd.concat(all_overlap_audits, axis=0, ignore_index=True)
    prev_all_df = pd.concat(all_prev_tables, axis=0, ignore_index=True) if len(all_prev_tables) > 0 else pd.DataFrame()
    merge_audit_df = pd.DataFrame(merge_audit_rows)

    audit_all_fp = os.path.join(cfg.OUT_DIR, "dataset_reports", "ALL_DATASETS__group_audit.csv")
    overlap_all_fp = os.path.join(cfg.OUT_DIR, "dataset_reports", "ALL_DATASETS__healthy_patient_overlap.csv")
    prev_all_fp = os.path.join(cfg.OUT_DIR, "dataset_reports", "ALL_DATASETS__flag_prevalence.csv")
    merge_audit_fp = os.path.join(cfg.OUT_DIR, "dataset_reports", "ALL_DATASETS__merge_audit.csv")

    audit_all_df.to_csv(audit_all_fp, index=False)
    overlap_all_df.to_csv(overlap_all_fp, index=False)
    prev_all_df.to_csv(prev_all_fp, index=False)
    merge_audit_df.to_csv(merge_audit_fp, index=False)

    print("Saved:", audit_all_fp)
    print("Saved:", overlap_all_fp)
    print("Saved:", prev_all_fp)
    print("Saved:", merge_audit_fp)

    return all_datasets, all_subsets, audit_all_df, overlap_all_df, prev_all_df, merge_audit_df
