#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   PRIVATE_INPUT=/secure/path/to/private_inputs \
#   PRIVATE_WORK=/secure/path/to/work \
#   PUBLIC_OUT=./results \
#   bash analysis/run_all.sh

PRIVATE_INPUT="${PRIVATE_INPUT:?Set PRIVATE_INPUT to the directory containing the private CSV inputs}"
PRIVATE_WORK="${PRIVATE_WORK:-./PRIVATE_work}"
PUBLIC_OUT="${PUBLIC_OUT:-./results}"
mkdir -p "$PRIVATE_WORK" "$PUBLIC_OUT"

# Full-CNM exports from validation/export_predictions.py are optional; when present,
# 01 also rebuilds the Full-CNM Stage-1 correction and checks it against the manifest.
FULL_ARGS=()
if [[ -f "$PRIVATE_INPUT/predictions_A_latent__UKB__ALL.csv" ]]; then
  FULL_ARGS=(--full-ukb "$PRIVATE_INPUT/predictions_A_latent__UKB__ALL.csv"
             --full-nako "$PRIVATE_INPUT/predictions_A_latent__NAKO__ALL.csv"
             --full-for "$PRIVATE_INPUT/predictions_A_latent__FOR2107__ALL.csv")
fi

python analysis/01_prepare_three_model_analysis_frame.py ${FULL_ARGS[@]+"${FULL_ARGS[@]}"} \
  --manifest "$PRIVATE_INPUT/final_embedding_ID_manifest_v1.csv" \
  --healthy-ukb "$PRIVATE_INPUT/predictions_A_latent_healthy_only__UKB__ALL.csv" \
  --healthy-nako "$PRIVATE_INPUT/predictions_A_latent_healthy_only__NAKO__ALL.csv" \
  --healthy-for "$PRIVATE_INPUT/predictions_A_latent_healthy_only__FOR2107__ALL.csv" \
  --dnm-ukb "$PRIVATE_INPUT/predictions_B_latent__UKB__ALL.csv" \
  --dnm-nako "$PRIVATE_INPUT/predictions_B_latent__NAKO__ALL.csv" \
  --dnm-for "$PRIVATE_INPUT/predictions_B_latent__FOR2107__ALL.csv" \
  --for-covariates "$PRIVATE_INPUT/covariate_FOR_merged.csv" \
  --out-frame "$PRIVATE_WORK/three_model_analysis_frame.csv" \
  --out-qc "$PUBLIC_OUT/stage1_qc.json"

python analysis/02_primary_three_model_analysis.py \
  --frame "$PRIVATE_WORK/three_model_analysis_frame.csv" \
  --out-dir "$PUBLIC_OUT" --bootstrap 10000 --permutations 10000

python analysis/03_balanced_robustness_three_model.py \
  --frame "$PRIVATE_WORK/three_model_analysis_frame.csv" \
  --out-dir "$PRIVATE_WORK/balanced" --matching-resamples 2000 --undersampling-iterations 1000
cp "$PRIVATE_WORK/balanced/Table_balanced_exact_matching.csv" "$PUBLIC_OUT/"
cp "$PRIVATE_WORK/balanced/Table_balanced_equal_n_undersampling.csv" "$PUBLIC_OUT/"

python analysis/04_residual_confound_audit.py \
  --frame "$PRIVATE_WORK/three_model_analysis_frame.csv" --out-dir "$PUBLIC_OUT"
python analysis/05_pooled_subject_clustered_sensitivity.py \
  --frame "$PRIVATE_WORK/three_model_analysis_frame.csv" --out-dir "$PUBLIC_OUT"
python analysis/06_for2107_diagnosis_three_model.py \
  --frame "$PRIVATE_WORK/three_model_analysis_frame.csv" --out-dir "$PUBLIC_OUT" --permutations 2000

echo "Complete. Public aggregate outputs: $PUBLIC_OUT"
echo "Participant-level intermediates (keep private): $PRIVATE_WORK"
