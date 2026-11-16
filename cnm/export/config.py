"""Configuration and device for the embedding / prediction export scripts.

Paths are read from environment variables; see paths.env.example.
"""

import os
from dataclasses import dataclass
from typing import Tuple

import torch


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


@dataclass
@dataclass
class CFG:
    # UKB
    UKB_LABELS_CSV: str = os.environ.get("UKB_LABELS_CSV", "<UKB_LABELS_CSV>")
    UKB_HEALTHY_IDS_CSV: str = os.environ.get("UKB_HEALTHY_IDS_CSV", "<UKB_HEALTHY_IDS_CSV>")
    UKB_MRI_DIR: str = os.environ.get("UKB_MRI_DIR", "<UKB_MRI_DIR>")
    UKB_MRI_PATTERN: str = "mwp1sub-*ses-01_T1w.nii*"
    UKB_ID_REGEX: str = r"mwp1sub-(.+?)_ses-01_T1w\.nii(\.gz)?$"

    # NAKO
    NAKO_LABELS_CSV: str = os.environ.get("NAKO_EVAL_LABELS_CSV", "<NAKO_EVAL_LABELS_CSV>")
    NAKO_MRI_DIR: str = os.environ.get("NAKO_MRI_DIR", "<NAKO_MRI_DIR>")
    NAKO_MRI_PATTERN: str = "mwp1sub-*_ses-01_acq-SAG_ce-ND_rec-DEFACED_T1w.nii*"
    NAKO_ID_REGEX: str = r"mwp1sub-(.+?)_ses-01_acq-SAG_ce-ND_rec-DEFACED_T1w\.nii(\.gz)?$"

    # FOR2107
    FOR_HEALTHY_CSV: str = os.environ.get("FOR2107_HEALTHY_CSV", "<FOR2107_HEALTHY_CSV>")
    FOR_PATIENT_CSV: str = os.environ.get("FOR2107_PATIENT_CSV", "<FOR2107_PATIENT_CSV>")
    FOR_MRI_DIR: str = os.environ.get("FOR2107_MRI_DIR", "<FOR2107_MRI_DIR>")
    FOR_MRI_PATTERN: str = "mwp1sub-*_ses-01_T1w.nii*"
    FOR_ID_REGEX: str = r"mwp1sub-(.+?)_ses-01_T1w\.nii(\.gz)?$"

    # Trained models
    MODEL_DIR_CANDIDATES: Tuple[str, ...] = (
        os.path.join(os.environ.get("CNM_RUN_DIR", "<CNM_RUN_DIR>"), "FULL_A_vs_B_LATENT", "models"),
    )

    # Healthy-only CNM run
    HEALTHY_ROOT_CANDIDATES: Tuple[str, ...] = (
        os.path.join(os.environ.get("CNM_RUN_DIR", "<CNM_RUN_DIR>"), "HEALTHY_ONLY_CNM_SAME_DNM_IDS"),
    )

    # NAKO healthy label table used to rebuild the ridge training set.
    NAKO_TRAIN_HEALTHY_CSV: str = os.environ.get("NAKO_HEALTHY_LABELS_CSV", "<NAKO_HEALTHY_LABELS_CSV>")
    RIDGE_ALPHA: float = 10.0

    # Output
    OUT_DIR: str = os.path.join(os.environ.get("CNM_RUN_DIR", "<CNM_RUN_DIR>"), "predictions_full")

    # MRI preprocessing
    TARGET_SHAPE: Tuple[int, int, int] = (80, 80, 80)

    # Dataloader
    BATCH: int = 64
    NUM_WORKERS: int = 12

    # Analysis options
    AGE_BIN_WIDTH: int = 3
    AUTO_FLAG_MIN_NON_NA: int = 10
    INCLUDE_DIAGNOSIS_SUBSETS: bool = True
    RAISE_ON_HEALTHY_PATIENT_OVERLAP: bool = True

    # Save options
    SAVE_EMBEDDINGS_AS_FLOAT16: bool = True
    SAVE_FULL_METHOD_EMBEDDINGS: bool = True
    SAVE_SUBSET_EMBEDDINGS: bool = True
    SAVE_FULL_METADATA_CSV: bool = True

    # Columns excluded from auto diagnosis subsets
    BASE_EXCLUDE_FLAG_COLS: Tuple[str, ...] = (
        "ID", "age", "sex", "site", "cohort_status", "dataset", "file_path", "age_bin",
        "source_csv", "group_source", "basis_age", "basis_sex", "Healthy_ID",
        "patient_like", "healthy_like"
    )

    # Per-dataset exclusions for diagnosis subsets
    UKB_EXCLUDE_FLAG_COLS: Tuple[str, ...] = ()
    NAKO_EXCLUDE_FLAG_COLS: Tuple[str, ...] = ("basis_sex",)
    FOR_EXCLUDE_FLAG_COLS: Tuple[str, ...] = (
        "drug_use",
        "SZ_Subtype",
        "Depression_Subtyp",
        "Other_Substance_Use_Disorder_Type_Current",
        "Other_Substance_Use_Disorder_Type_Lifetime",
        "Healthy_ID",
    )


cfg = CFG()
