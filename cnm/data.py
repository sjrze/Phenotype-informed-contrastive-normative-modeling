"""Cohort data frames for NAKO (development), FOR2107 and UK Biobank."""

import os
import re
import glob
from typing import Optional

import numpy as np
import pandas as pd

from cnm.config import cfg



def _collect_mri_paths(mri_dir: str, pattern: str, id_regex: str = r"sub-(\d+)") -> pd.DataFrame:
    glob_pat = os.path.join(mri_dir, "**", pattern)
    paths = glob.glob(glob_pat, recursive=True)
    if not paths:
        raise FileNotFoundError(f"No MRI found at pattern: {glob_pat}")
    ID_RE = re.compile(id_regex)
    rows = []
    for fp in paths:
        m = ID_RE.search(fp)
        if m:
            rows.append({"ID": str(m.group(1)), "file_path": fp})
    df_mri = pd.DataFrame(rows).drop_duplicates("ID")
    return df_mri


def _ensure_age_col(df: pd.DataFrame) -> pd.DataFrame:
    if "age" in df.columns:
        return df
    if "basis_age" in df.columns:
        return df.rename(columns={"basis_age": "age"})
    if "label" in df.columns:
        return df.rename(columns={"label": "age"})
    return df


def _read_id_age_csv(fp: str) -> pd.DataFrame:
    df = pd.read_csv(fp)
    if "ID" not in df.columns:
        for cand in ["id", "subject_id", "eid", "participant_id"]:
            if cand in df.columns:
                df = df.rename(columns={cand: "ID"})
                break
    df["ID"] = df["ID"].astype(str)
    df = _ensure_age_col(df)
    if "age" in df.columns:
        df["age"] = pd.to_numeric(df["age"], errors="coerce")
    return df


def build_internal_dataframe() -> pd.DataFrame:
    df_mri = _collect_mri_paths(cfg.MRI_DIR, cfg.MRI_PATTERN, id_regex=r"sub-(\d+)")

    df_h = pd.read_csv(cfg.HEALTHY_CSV)
    df_p = pd.read_csv(cfg.PATIENT_CSV)

    df_h["ID"] = df_h["ID"].astype(str)
    df_p["ID"] = df_p["ID"].astype(str)

    df_h = _ensure_age_col(df_h)
    df_p = _ensure_age_col(df_p)

    df_h["diag"] = 0
    df_p["diag"] = 1

    overlap = set(df_h["ID"]).intersection(set(df_p["ID"]))
    if overlap:
        print(f"Removing {len(overlap)} overlapping IDs from healthy")
        df_h = df_h[~df_h.ID.isin(overlap)]

    df = pd.concat([df_h, df_p], ignore_index=True)

    if "age" in df.columns:
        df = df.dropna(subset=["age"]).copy()
        df["age"] = df["age"].astype(float)

    df = df.merge(df_mri, on="ID", how="inner")
    print(f"Internal after MRI merge: {len(df)} subjects")

    if os.path.exists(cfg.FREESURFER_CSV):
        df_fs = pd.read_csv(cfg.FREESURFER_CSV)
        df_fs["ID"] = df_fs["ID"].astype(str)
        df = df.merge(df_fs, on="ID", how="left")
        print(f"Merged FreeSurfer: {df_fs.shape[1] - 1} features")

    phq = _read_id_age_csv(cfg.NAKO_PHQ9_POS_CSV)
    gad = _read_id_age_csv(cfg.NAKO_GAD_POS_CSV)
    alc = _read_id_age_csv(cfg.NAKO_ALC_POS_CSV)
    strk = _read_id_age_csv(cfg.NAKO_STROKE_POS_CSV)

    set_phq = set(phq["ID"].astype(str))
    set_gad = set(gad["ID"].astype(str))
    set_alc = set(alc["ID"].astype(str))
    set_strk = set(strk["ID"].astype(str))

    df["case_dep"] = df["ID"].isin(set_phq).astype(int)
    df["case_anx"] = df["ID"].isin(set_gad).astype(int)
    df["case_alc"] = df["ID"].isin(set_alc).astype(int)
    df["case_strk"] = df["ID"].isin(set_strk).astype(int)
    df["case_any"] = ((df["case_dep"] + df["case_anx"] + df["case_alc"] + df["case_strk"]) > 0).astype(int)
    # Phenotype indicators are kept for stratification and diagnostics;
    # they are excluded from the tabular inputs in main().
    def _age_diff_report(name: str, src: pd.DataFrame):
        if "age" not in src.columns:
            return
        tmp = df[["ID", "age"]].merge(src[["ID", "age"]], on="ID", how="inner", suffixes=("_main", "_src"))
        if len(tmp) == 0:
            return
        d = np.abs(tmp["age_main"].to_numpy() - tmp["age_src"].to_numpy())
        print(f"NAKO {name}: matched ages n={len(d)} | mean|diff|={float(np.nanmean(d)):.4f} | max|diff|={float(np.nanmax(d)):.4f}")

    _age_diff_report("PHQ9+", phq)
    _age_diff_report("GAD+", gad)
    _age_diff_report("ALC+", alc)
    _age_diff_report("STROKE+", strk)

    print(f"Final internal df: {len(df)} rows, {len(df.columns)} cols")
    print("NAKO phenotype counts (after MRI merge):",
          {k: int(df[k].sum()) for k in ["case_dep", "case_anx", "case_alc", "case_strk", "case_any"]})
    return df


def build_for2107_dataframe() -> Optional[pd.DataFrame]:
    try:
        df_mri = _collect_mri_paths(cfg.EXTERNAL_MRI_DIR, cfg.EXTERNAL_MRI_PATTERN, id_regex=r"sub-(\d+)")
    except FileNotFoundError as e:
        print("WARNING:", str(e))
        return None

    df_h = pd.read_csv(cfg.EXTERNAL_HEALTHY_CSV)
    df_p = pd.read_csv(cfg.EXTERNAL_PATIENT_CSV)

    df_h["ID"] = df_h["ID"].astype(str)
    df_p["ID"] = df_p["ID"].astype(str)

    df_h = _ensure_age_col(df_h)
    df_p = _ensure_age_col(df_p)

    df_h["diag"] = 0
    df_p["diag"] = 1

    overlap = set(df_h["ID"]).intersection(set(df_p["ID"]))
    if overlap:
        print(f"Removing {len(overlap)} overlapping IDs from external healthy")
        df_h = df_h[~df_h.ID.isin(overlap)]

    df = pd.concat([df_h, df_p], ignore_index=True)

    if "age" in df.columns:
        df = df.dropna(subset=["age"]).copy()
        df["age"] = df["age"].astype(float)

    df = df.merge(df_mri, on="ID", how="inner")
    print(f"FOR2107 after MRI merge: {len(df)} subjects")
    return df


def build_ukb_dataframe() -> Optional[pd.DataFrame]:
    pattern = os.path.join(cfg.UKB_MRI_DIR, cfg.UKB_MRI_PATTERN)
    nifti_files = glob.glob(pattern)
    print(f"UKB: Found {len(nifti_files)} NIfTI files with pattern: {pattern}")
    if len(nifti_files) == 0:
        print("WARNING: UKB has 0 NIfTI files. Skipping UKB.")
        return None

    rows = []
    ID_RE = re.compile(cfg.UKB_ID_REGEX)
    for fp in nifti_files:
        fname = os.path.basename(fp)
        m = ID_RE.search(fname)
        if m:
            rows.append({"ID": str(m.group(1)), "file_path": fp})

    if not rows:
        print("WARNING: no UKB filenames matched UKB_ID_REGEX. Skipping UKB.")
        print("First few files:", nifti_files[:10])
        return None

    images_df = pd.DataFrame(rows).drop_duplicates("ID")
    images_df["ID"] = images_df["ID"].astype(str)
    print(f"UKB image table: {len(images_df)} rows, {images_df['ID'].nunique()} unique IDs.")

    if not os.path.exists(cfg.UKB_COMBINED_LABELS_CSV):
        print(f"WARNING: UKB combined_labels not found: {cfg.UKB_COMBINED_LABELS_CSV}")
        return None

    df_lab = pd.read_csv(cfg.UKB_COMBINED_LABELS_CSV)
    if "ID" not in df_lab.columns:
        for cand in ["eid", "subject_id", "participant_id"]:
            if cand in df_lab.columns:
                df_lab = df_lab.rename(columns={cand: "ID"})
                break
    if "ID" not in df_lab.columns:
        print("WARNING: combined_labels.csv has no ID/eid/subject_id/participant_id. Skipping UKB.")
        return None

    df_lab["ID"] = df_lab["ID"].astype(str)
    df_lab = _ensure_age_col(df_lab)
    if "age" in df_lab.columns:
        df_lab["age"] = pd.to_numeric(df_lab["age"], errors="coerce")

    for c in ["GAD7_high", "PHQ9_high", "HighRiskDrinker", "RDS4_severely_depressed", "ANY_FLAG"]:
        if c in df_lab.columns:
            if df_lab[c].dtype == object:
                df_lab[c] = df_lab[c].astype(str).str.strip().str.lower().map({"true": True, "false": False})
            df_lab[c] = df_lab[c].fillna(False).astype(bool)

    df_ukb = df_lab.merge(images_df, on="ID", how="inner")

    df_ukb["case_anx"] = df_ukb["GAD7_high"].astype(int) if "GAD7_high" in df_ukb.columns else 0
    dep = np.zeros(len(df_ukb), dtype=bool)
    if "PHQ9_high" in df_ukb.columns:
        dep |= df_ukb["PHQ9_high"].to_numpy()
    if "RDS4_severely_depressed" in df_ukb.columns:
        dep |= df_ukb["RDS4_severely_depressed"].to_numpy()
    df_ukb["case_dep"] = dep.astype(int)
    df_ukb["case_alc"] = df_ukb["HighRiskDrinker"].astype(int) if "HighRiskDrinker" in df_ukb.columns else 0
    df_ukb["case_any"] = df_ukb["ANY_FLAG"].astype(int) if "ANY_FLAG" in df_ukb.columns else (
        ((df_ukb["case_dep"] + df_ukb["case_anx"] + df_ukb["case_alc"]) > 0).astype(int)
    )

    df_ukb["control_strict"] = ((df_ukb["case_dep"] + df_ukb["case_anx"] + df_ukb["case_alc"]) == 0).astype(int)

    if os.path.exists(cfg.UKB_HEALTHY_CSV):
        df_ids = pd.read_csv(cfg.UKB_HEALTHY_CSV)
        if "ID" not in df_ids.columns:
            for cand in ["eid", "subject_id", "participant_id"]:
                if cand in df_ids.columns:
                    df_ids = df_ids.rename(columns={cand: "ID"})
                    break
        if "ID" in df_ids.columns:
            df_ids["ID"] = df_ids["ID"].astype(str)
            set_h = set(df_ids["ID"].astype(str))
            df_ukb["in_healthy_ids_file"] = df_ukb["ID"].isin(set_h).astype(int)
        else:
            df_ukb["in_healthy_ids_file"] = 0
    else:
        df_ukb["in_healthy_ids_file"] = 0

    df_ukb["diag"] = df_ukb["case_any"].astype(int)

    if "age" in df_ukb.columns:
        df_ukb = df_ukb.dropna(subset=["age"]).copy()
        df_ukb["age"] = df_ukb["age"].astype(float)

    print(f"UKB after MRI merge: {len(df_ukb)} subjects")
    print("UKB phenotype counts:",
          {k: int(df_ukb[k].sum()) for k in ["case_dep", "case_anx", "case_alc", "case_any", "control_strict", "in_healthy_ids_file"]})
    return df_ukb
