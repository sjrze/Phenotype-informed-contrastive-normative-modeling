# Input files for `analysis/`

`analysis/run_all.sh` expects the files below in one private directory (`PRIVATE_INPUT`).
They contain participant-level data and are not part of this repository; only their column layout is documented here.

## final_embedding_ID_manifest_v1.csv

Frozen participant manifest: one row per cohort and participant, with evaluation role, frozen healthy-reference membership, covariates, the frozen Full-CNM and DNM corrected BAG, instrument scores, threshold flags and secondary diagnosis flags.

`cohort`, `ID`, `evaluation_role`, `A_latent_required`, `B_latent_required`, `common_A_B_ID`, `original_group`, `fixed_primary_healthy`, `fixed_reference_exclusion_reasons`, `any_primary_symptom_case`, `age`, `sex_numeric`, `sex_label`, `site`, `TIV`, `CNM_BAG_corrected`, `DNM_BAG_corrected`, `CNM_age_prediction`, `DNM_age_prediction`, `PHQ9_instrument_label`, `PHQ9_score`, `PHQ9_primary_threshold`, `PHQ9_primary_case`, `PHQ9_low_score_reference_eligible`, `PHQ9_severity_bin`, `GAD7_instrument_label`, `GAD7_score`, `GAD7_primary_threshold`, `GAD7_primary_case`, `GAD7_low_score_reference_eligible`, `GAD7_severity_bin`, `AUDIT_instrument_label`, `AUDIT_score`, `AUDIT_primary_threshold`, `AUDIT_primary_case`, `AUDIT_low_score_reference_eligible`, `AUDIT_severity_bin`, `UKB_secondary_AUDITC_score`, `UKB_secondary_AUDITC_ge8_case`, `UKB_secondary_AUDITC_low_0_2_reference_eligible`, `UKB_secondary_AUDITC_bin`, `UKB_AUD_icd10`, `UKB_MDD_icd10`, `UKB_ANX_icd10`, `UKB_SCZ_icd10`, `UKB_BIPOLAR_icd10`, `UKB_ADHD_icd10`, `UKB_BPD_icd10`, `UKB_ALZ_icd10`, `UKB_MDD_self_report`, `UKB_ANX_self_report`, `FOR2107_is_mdd`, `FOR2107_is_bipolar`, `FOR2107_is_psychotic`, `FOR2107_is_gad`, `FOR2107_is_panic`, `FOR2107_is_social_anxiety`, `FOR2107_is_specific_phobia`, `FOR2107_is_agoraphobia`, `FOR2107_is_ocd`, `FOR2107_is_ptsd`, `FOR2107_is_eating_disorder`, `FOR2107_is_alcohol_use`, `FOR2107_is_other_substance`, `FOR2107_is_affective_any`, `FOR2107_is_anxiety_any`, `FOR2107_is_substance_any`, `FOR2107_patient_other_or_missing`

## predictions_A_latent_healthy_only__{UKB,NAKO,FOR2107}__ALL.csv and predictions_B_latent__{UKB,NAKO,FOR2107}__ALL.csv

Prediction exports written by validation/export_predictions_healthy_only.py (healthy-only CNM and DNM). The scripts use ID, age_pred, BAG and group_source; the remaining columns are cohort-specific labels carried through from the label files. Columns for UK Biobank:

`ID`, `GAD7_high`, `PHQ9_high`, `HighRiskDrinker`, `RDS4_severely_depressed`, `WM_poor_memory`, `ND_disease`, `ANY_FLAG`, `sex`, `site`, `age`, `file_path`, `dataset`, `group_source`, `age_bin`, `age_pred`, `BAG`, `subset`, `method`

## NAKO prediction exports (columns)

`ID`, `cohort_status`, `source_group`, `basis_age`, `basis_sex`, `Generalized_anxiety`, `PHQ9`, `anxiety_depression`, `depression`, `drug`, `memory_impairment`, `panic_disorder`, `risky_alcohol`, `stroke`, `trauma`, `age`, `sex`, `site`, `file_path`, `dataset`, `group_source`, `age_bin`, `age_pred`, `BAG`, `subset`, `method`

## FOR2107 prediction exports (columns)

`ID`, `age`, `site`, `sex`, `drug_use`, `SZ_Subtype`, `GenRisiko_MDD_gesichert`, `Depression_Subtyp`, `MDD_Current`, `MDD_Lifetime`, `Psychotic_Disorder_Type`, `Generalized_Anxiety_Disorder_Current`, `Generalized_Anxiety_Disorder_Lifetime`, `Panic_Disorder_Current`, `Panic_Disorder_Lifetime`, `Social_Anxiety_Disorder_Current`, `Social_Anxiety_Disorder_Lifetime`, `Eating_Disorder_current`, `Eating_Disorder_lifetime`, `OCD_Current`, `OCD_Lifetime`, `PTSD_Current`, `PTSD_Lifetime`, `Depression_With_Psychotic_Features_Current`, `Depression_With_Psychotic_Features_Lifetime`, `Alcohol_Use_Disorder_Current`, `Alcohol_Use_Disorder_Lifetime`, `Other_Substance_Use_Disorder_Current`, `Other_Substance_Use_Disorder_Lifetime`, `Other_Substance_Use_Disorder_Type_Current`, `Other_Substance_Use_Disorder_Type_Lifetime`, `Healthy_ID`, `cohort_status`, `source_csv`, `file_path`, `dataset`, `group_source`, `age_bin`, `age_pred`, `BAG`, `subset`, `method`

## predictions_A_latent__{UKB,NAKO,FOR2107}__ALL.csv (optional)

Full-CNM prediction exports from validation/export_predictions.py, same columns as above. When present, run_all.sh passes them to 01, which rebuilds the Full-CNM Stage-1 correction and reports its difference from the frozen Full-CNM BAG in stage1_qc.json.

## covariate_FOR_merged.csv

FOR2107 covariates used for the Stage-1 fit in the original FOR2107 healthy group.

`ID`, `age`, `site`, `sex`, `TIV`
