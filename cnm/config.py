"""Training configuration and device.

Paths are read from environment variables; see paths.env.example.
Entry scripts override fields where needed (e.g. RUN_DIR).
"""

import os
from dataclasses import dataclass
from typing import Tuple


import torch


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


@dataclass
@dataclass
class CFG:
    SEED: int = 42

    # Development populations
    TRAIN_MODEL_A_WITH_PATIENTS: bool = True
    TRAIN_MODEL_B_WITH_PATIENTS: bool = False

    # Optional: downsample CNM to the DNM split sizes (not used in the paper).
    MATCH_MODEL_A_TO_MODEL_B_SAMPLE_SIZE: bool = False
    MATCH_AGE_BIN_WIDTH: int = 5
    MATCH_SEED_OFFSET: int = 10000

    # NAKO development data
    MRI_DIR: str = os.environ.get("NAKO_MRI_DIR", "<NAKO_MRI_DIR>")
    HEALTHY_CSV: str = os.environ.get("NAKO_HEALTHY_LABELS_CSV", "<NAKO_HEALTHY_LABELS_CSV>")
    PATIENT_CSV: str = os.environ.get("NAKO_PATIENT_LABELS_CSV", "<NAKO_PATIENT_LABELS_CSV>")
    FREESURFER_CSV: str = os.environ.get("NAKO_FREESURFER_CSV", "<NAKO_FREESURFER_CSV>")
    MRI_PATTERN: str = "mwp1sub-*_ses-01_acq-SAG_ce-ND_rec-DEFACED_T1w.nii"

    # NAKO phenotype case lists (ID and age columns)
    NAKO_PHQ9_POS_CSV: str = os.environ.get("NAKO_PHQ9_POS_CSV", "<NAKO_PHQ9_POS_CSV>")
    NAKO_GAD_POS_CSV: str = os.environ.get("NAKO_GAD7_POS_CSV", "<NAKO_GAD7_POS_CSV>")
    NAKO_ALC_POS_CSV: str = os.environ.get("NAKO_ALCOHOL_POS_CSV", "<NAKO_ALCOHOL_POS_CSV>")
    NAKO_STROKE_POS_CSV: str = os.environ.get("NAKO_STROKE_POS_CSV", "<NAKO_STROKE_POS_CSV>")

    # FOR2107
    EXTERNAL_MRI_DIR: str = os.environ.get("FOR2107_MRI_DIR", "<FOR2107_MRI_DIR>")
    EXTERNAL_HEALTHY_CSV: str = os.environ.get("FOR2107_HEALTHY_CSV", "<FOR2107_HEALTHY_CSV>")
    EXTERNAL_PATIENT_CSV: str = os.environ.get("FOR2107_PATIENT_CSV", "<FOR2107_PATIENT_CSV>")
    EXTERNAL_MRI_PATTERN: str = "mwp1sub-*_ses-01_T1w.nii"

    # UK Biobank
    UKB_MRI_DIR: str = os.environ.get("UKB_MRI_DIR", "<UKB_MRI_DIR>").replace(" ", "")
    UKB_MRI_PATTERN: str = "mwp1sub-*ses-01_T1w.nii*"
    UKB_HEALTHY_CSV: str = os.environ.get("UKB_TRAINING_HEALTHY_IDS_CSV", "<UKB_TRAINING_HEALTHY_IDS_CSV>")
    UKB_COMBINED_LABELS_CSV: str = os.environ.get("UKB_TRAINING_LABELS_CSV", "<UKB_TRAINING_LABELS_CSV>")
    UKB_ID_REGEX: str = r"mwp1sub-(\d+)_ses-01_T1w\.nii(\.gz)?$"

    # MRI preprocessing
    TARGET_SHAPE = (80, 80, 80)

    # Model dimensions
    MRI_LATENT: int = 1024
    TAB_LATENT: int = 1024
    PROJ_DIM: int = 512

    # Training
    BATCH: int = 128
    NUM_WORKERS: int = 12
    ENCODER_LR: float = 1e-4
    HEAD_LR: float = 5e-4
    WD: float = 1e-4

    # Tabular-neighbour positives
    USE_TABNN_POS: bool = True
    TABNN_TOPK_POS: int = 10
    TABNN_AGE_GATE: bool = False
    TABNN_MIN_POS: int = 2
    TABNN_SIM_WEIGHTED: bool = True
    TABNN_TAU_TAB: float = 0.15
    TABNN_MAX_POS_AGE_DIFF: float = 5.0

    # Epochs
    MODEL_A_EPOCHS: int = 100
    MODEL_B_EPOCHS: int = 100

    # Contrastive objective
    TEMPERATURE: float = 0.15
    AGE_WEIGHT_PHASE1: float = 0.001
    CLIP_STD_WEIGHT: float = 0.05

    # Tabular-branch regularization
    TAB_WINSOR_Q: float = 0.05
    TAB_MASK_PROB: float = 0.15
    TAB_RECON_WEIGHT: float = 0.10

    # Variance regularization
    VAR_WEIGHT: float = 1.0e-3
    VAR_TARGET_STD: float = 1.0
    MAX_MRI_CACHE_ITEMS: int = 500   # per process

    # Splits: 64/16/20 train/validation/development-test
    TEST_SIZE: float = 0.20
    VAL_SPLIT: float = 0.20

    # Ridge age readout
    RIDGE_ALPHA: float = 10.0

    # Binning
    AGE_BIN_WIDTH: int = 5

    # Augmentation
    AUGMENT_TRAIN: bool = True

    # Output
    OUT_DIR: str = os.environ.get("CNM_RUN_DIR", "<CNM_RUN_DIR>")

    # Optimization
    GRAD_CLIP_NORM: float = 1.0
    DROPOUT_P: float = 0.2
    USE_COSINE_SCHED: bool = True
    WARMUP_EPOCHS: int = 5
    DETERMINISTIC: bool = False
    EARLY_STOP_PATIENCE: int = 15
    USE_EARLY_STOP: bool = True

    # Mixed precision
    USE_AMP: bool = True

    # Run folder, set by the entry script
    RUN_DIR: str = ""

    # Save embeddings
    SAVE_EMBEDDINGS: bool = True

    # Column-name patterns removed from the tabular inputs
    DROP_TAB_PATTERNS: Tuple[str, ...] = (
        os.environ.get("TAB_DROP_PATTERN", "<TAB_DROP_PATTERN>"),
    )


cfg = CFG()
