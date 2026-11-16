# CNM vs DNM: Phenotype-informed contrastive normative modeling of MRI brain age

Code accompanying the manuscript:

**Rezaei, S., et al. (2026).** *Phenotype-informed contrastive normative modeling for clinically sensitive MRI brain-age deviations.* Manuscript in preparation.

The study compares two structural-MRI representation strategies:

- **CNM (Contrastive Normative Modeling):** A 3D ResNet MRI encoder trained jointly with a tabular phenotype encoder. Positive pairs in the contrastive objective are defined using participants' nearest neighbours in the tabular embedding space.
- **DNM (Deep Normative Modeling):** The same MRI encoder architecture trained to predict chronological age using a strictly healthy reference population.

Both models are developed using NAKO data. Brain-age gaps (BAGs) and latent-space directions derived from their 1,024-dimensional MRI embeddings are evaluated in held-out NAKO participants and independently assessed in UK Biobank and FOR2107.

## Repository layout

```
cnm/                         Shared code
  config.py                  Training configuration (paths from environment variables)
  data.py, tabular.py        Cohort tables; tabular preprocessing
  mri.py, datasets.py        MRI loading/augmentation; PyTorch datasets
  models.py, losses.py       3D ResNet, tabular encoder/decoder, heads; CNM losses
  training.py                Optimizer, schedule and training loops
  readout.py, splits.py      Ridge age readout and export; split helpers
  matching.py                Optional sample-size matching (not used in the paper)
  export/                    Cohort builders and embedding export for trained encoders
training/
  train_cnm_dnm.py           Train CNM and DNM, fit ridge age readouts, save split manifest
  train_cnm_healthy_only.py  Development-matched sensitivity: retrain CNM on the DNM participants
validation/
  export_predictions.py               Embeddings, predicted age and raw BAG for CNM and DNM
  export_predictions_healthy_only.py  Same for the development-matched CNM
analysis/                    BAG analyses (Stage-1 correction, threshold, direct paired,
                             continuous, balancing, confound audit, GEE, FOR2107 diagnoses)
directional/                 PCA and latent-direction analyses
  01_pca_directional_analysis.py   PCA geometry and 20-PC direction tests
  02_cross_cohort_transfer.py      UK Biobank -> NAKO fixed-direction transfer
  03_severity_directions.py        Severity-bin directions
  04_diagnosis_directions.py       UKB and FOR2107 diagnosis directions
  05_diagnosis_2d_bootstrap.py     Bootstrap ellipses for diagnosis figures
  06_exclusive_overlap_angles.py   Exclusive/overlap groups, pairwise angles, exclusive severity
  figures/                         Direction and PCA figures
  inputs.example.json              Input file list for 01
secondary/
  ukb_auditc_icd_secondary.py UK Biobank AUDIT-C, ICD-10 and self-report analyses
results/                     Aggregate result tables (no participant-level data)
docs/input_files.md          Column layout of the private inputs used by analysis/
paths.env.example            Path configuration template
```

## Model and training settings

| Setting | Value |
|---|---|
| MRI input | CAT12 grey-matter maps, resized to 80×80×80, min–max scaled to [0, 1] per volume |
| MRI encoder | 3D ResNet-18, 1024-D latent |
| CNM tabular branch | 125 variables; winsorized at 5%, mean-imputed with missingness indicators, standardized (fitted on the training split) |
| CNM projection heads | 512-D, L2-normalized before similarity |
| CNM loss | tabular-neighbour contrastive (1.0) + participant-paired contrastive (0.05) + age MSE (0.001) + masked tabular reconstruction, 15% mask (0.1) + variance regularization (0.001) |
| Neighbour positives | top-10, at least 2, similarity-weighted (τ = 0.15); contrastive temperature 0.15 |
| DNM loss | age MSE (1.0) |
| Optimization | AdamW, batch 128, weight decay 1e-4, MRI encoder LR 1e-4, other modules LR 5e-4, cosine schedule with 5 warm-up epochs, gradient clipping 1.0, dropout 0.2, mixed precision, ≤100 epochs, early stopping patience 15 |
| Splits | 64/16/20 train/validation/development-test (CNM 19,363/4,841/6,051; DNM 7,815/1,954/2,443) |
| Age readout | ridge regression (α = 10) on the frozen 1024-D latent, fitted on the DNM training controls |

All settings are in `cnm/config.py`.

## Configuration

Paths are read from environment variables. Copy the template, fill in your local paths, and load it before running any script:

```bash
cp paths.env.example paths.env      # paths.env is git-ignored
set -a; source paths.env; set +a
pip install -r requirements.txt
```

Variables that are not set keep their `<PLACEHOLDER>` value, and the script fails on the first file it cannot find.

## Running the pipeline

```bash
# 1. Train CNM and DNM (GPU). Writes $CNM_RUN_DIR/FULL_A_vs_B_LATENT/
python training/train_cnm_dnm.py

# 2. Embeddings and age predictions for all cohorts
python validation/export_predictions.py

# 3. Development-matched sensitivity analysis (reuses the DNM split from step 1)
python training/train_cnm_healthy_only.py
python validation/export_predictions_healthy_only.py

# 4. BAG analyses (CPU)
PRIVATE_INPUT=/secure/inputs PRIVATE_WORK=/secure/work PUBLIC_OUT=./results \
  bash analysis/run_all.sh

# 5. PCA and direction analyses (CPU)
python directional/01_pca_directional_analysis.py
python directional/02_cross_cohort_transfer.py \
  --coordinates "$CNM_DIRECTIONAL_DIR/source_results/subject_level_pc_coordinates.csv" \
  --out "$CNM_DIRECTIONAL_DIR/tables/Table_exact_cross_cohort_validation.csv"
python directional/03_severity_directions.py
python directional/04_diagnosis_directions.py
python directional/05_diagnosis_2d_bootstrap.py
python directional/06_exclusive_overlap_angles.py
python directional/figures/exclusive_overlap_figures.py

# 6. UK Biobank secondary analyses
python secondary/ukb_auditc_icd_secondary.py
```

Notes:

- Step 4 reads the frozen participant manifest and the prediction exports listed in `docs/input_files.md`. Stage-1 confound correction (`raw BAG ~ age + age² + sex + TIV + sex×age + sex×age² + site`, fitted in each cohort's original healthy group) is done in `analysis/01`. It is checked against the frozen DNM BAG and, if the Full-CNM exports are provided, against the frozen Full-CNM BAG.
- Step 5 needs a development split manifest (`cohort, ID, split, healthy_for_common_pca`) built from `results/training_manifest.json` of step 1. It also needs the frozen manifest and the embedding files listed in `directional/inputs.example.json`. Script 01 stops if any PCA-fit participant is in the NAKO evaluation set.
- Steps 4–6 write participant-level intermediates (analysis frame, PC coordinates). Keep these private; `results/` holds aggregate tables only.

## Results

`results/` contains the aggregate tables from the BAG analysis rerun:

| File | Paper |
|---|---|
| `Table_age_performance_three_models.csv` | Supplementary Tables 3, 22, 27 |
| `Table_primary_threshold_three_models.csv` | Table 1; Supplementary Tables 4, 20 |
| `Table_direct_model_by_group.csv` | Table 1; Supplementary Tables 5, 20 |
| `Table_standardized_direct_sensitivity.csv` | Supplementary Table 19 |
| `Table_continuous_spearman_three_models.csv` | Supplementary Table 6 (Spearman) |
| `Table_severity_descriptive_three_models.csv` | Supplementary Table 7 (descriptive) |
| `Table_balanced_exact_matching.csv`, `Table_balanced_equal_n_undersampling.csv` | Supplementary Tables 8, 21 |
| `Table_residual_confound_*.csv` | Supplementary Table 9 |
| `Table_pooled_GEE_current_manifest.csv`, `Table_pooled_standardized_g_*.csv` | Supplementary Methods S17 |
| `Table_FOR2107_diagnosis_*.csv` | Supplementary Table 18 |
| `stage1_qc.json` | Stage-1 correction check |

The directional scripts reproduce Supplementary Tables 10–11 and the transfer results; the secondary script reproduces Supplementary Tables 16–17. Cells with fewer than 10 participants are suppressed (`<10`).

## Scope

Not yet included:

- the regional anatomy analyses (direct and model-derived regional mapping) and the BAG figure scripts;
- `run_nature_analysis.py`, the primary analysis module that `secondary/ukb_auditc_icd_secondary.py` imports;
- the script that builds the development split manifest for `directional/01`;
- the step that formats the directional result tables read by `directional/figures/paper_figures.py` and `direction_figures_2d.py`.

## Data availability

No participant-level data, identifiers, embeddings or model weights are included. The cohorts are available on application:

- UK Biobank: <https://www.ukbiobank.ac.uk>
- NAKO (German National Cohort): <https://nako.de>
- FOR2107: via the FOR2107 consortium

## Requirements

Python ≥ 3.10 and the packages in `requirements.txt`. Training requires a CUDA GPU; all other steps run on CPU.

## Citation

### Data Protection and Code Availability

This repository provides research code and selected aggregate results supporting the study. To comply with data protection requirements and cohort-specific access agreements, participant-level data, personal identifiers, neuroimaging data, and derived participant-level representations are not publicly distributed.

Sensitive information, including internal directory structures, file paths, and institution-specific configurations, has been removed or replaced with placeholders.

Reproducing the analyses requires authorized access to the original datasets and corresponding input files. Data access is governed by the respective policies of the German National Cohort (NAKO), UK Biobank, and FOR2107.


