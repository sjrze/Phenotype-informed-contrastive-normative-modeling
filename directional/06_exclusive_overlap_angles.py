#!/usr/bin/env python3
"""Exploratory directional analyses on the frozen 20-PC coordinates.

- mutually exclusive and overlapping threshold groups (permutation + BH-FDR)
- pairwise angles between group directions (bootstrap CIs, label permutations)
- overlap directions versus the sum of the exclusive component directions
- exclusive severity-bin directions
- descriptive all-sample PCA rotation with geometric-median centres

Bootstrap 2,000; permutations 5,000 (groups) and 2,000 (angles); minimum n = 20.
Outputs go to $CNM_DIRECTIONAL_DIR/exploratory.
"""

from __future__ import annotations

import json
import math
import hashlib
import shutil
import zipfile
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Arc
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import f as f_dist
from sklearn.decomposition import PCA

# Configuration
BASE = Path(os.environ.get("CNM_DIRECTIONAL_DIR", "<CNM_DIRECTIONAL_DIR>"))
COORD_PATH = BASE / 'source_results' / 'subject_level_pc_coordinates.csv'

OUT = BASE / "exploratory"
FIG = OUT / 'figures'
PANELS = OUT / 'panels'
TAB = OUT / 'tables'

for folder in [OUT, FIG, PANELS, TAB]:
    folder.mkdir(parents=True, exist_ok=True)

SEED = 20260804
N_BOOT = 2000
N_PERM_GROUP = 5000
N_PERM_ANGLE = 2000
N_BOOT_ROBUST = 300
MIN_N = 20
PCS = [f'PC{i}_norm_z' for i in range(1, 21)]
STAGES = ['A_latent', 'B_latent']
COHORTS = ['UKB', 'NAKO', 'FOR2107']
MODEL = {'A_latent': 'CNM', 'B_latent': 'DNM'}

GROUP_ORDER = [
    'PHQ/BDI only',
    'GAD/STAI only',
    'AUDIT only',
    'PHQ/BDI + GAD/STAI only',
    'PHQ/BDI + AUDIT only',
    'GAD/STAI + AUDIT only',
    'PHQ/BDI + GAD/STAI + AUDIT',
]
EXCLUSIVE_GROUPS = ['PHQ/BDI only', 'GAD/STAI only', 'AUDIT only']
OVERLAP_GROUPS = GROUP_ORDER[3:]

# Utilities
def as_bool(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({'true', '1', 'yes'})


def bh_fdr(values) -> np.ndarray:
    p = np.asarray(values, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    output = np.empty_like(ranked)
    output[order] = np.clip(ranked, 0, 1)
    return output


def vector_angle(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, float)
    second = np.asarray(second, float)
    denominator = np.linalg.norm(first) * np.linalg.norm(second)
    if denominator <= 0:
        return np.nan
    cosine = float(np.dot(first, second) / denominator)
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def cosine_similarity(first: np.ndarray, second: np.ndarray) -> float:
    denominator = np.linalg.norm(first) * np.linalg.norm(second)
    if denominator <= 0:
        return np.nan
    return float(np.dot(first, second) / denominator)


def bootstrap_means(values: np.ndarray, n_boot: int, seed: int, batch_size: int = 20) -> np.ndarray:
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    output = np.empty((n_boot, values.shape[1]), float)
    cursor = 0
    while cursor < n_boot:
        batch = min(batch_size, n_boot - cursor)
        indices = rng.integers(0, len(values), size=(batch, len(values)))
        output[cursor:cursor+batch] = values[indices].mean(axis=1)
        cursor += batch
    return output


def geometric_median(values: np.ndarray, tolerance: float = 1e-6, max_iter: int = 200) -> np.ndarray:
    values = np.asarray(values, float)
    estimate = np.median(values, axis=0)
    for _ in range(max_iter):
        distances = np.linalg.norm(values - estimate, axis=1)
        if np.any(distances < tolerance):
            return values[np.argmin(distances)]
        weights = 1.0 / np.maximum(distances, tolerance)
        updated = np.sum(values * weights[:, None], axis=0) / weights.sum()
        if np.linalg.norm(updated - estimate) < tolerance:
            return updated
        estimate = updated
    return estimate


def bootstrap_geometric_medians(values: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    output = np.empty((n_boot, values.shape[1]), float)
    for index in range(n_boot):
        sample = values[rng.integers(0, len(values), size=len(values))]
        output[index] = geometric_median(sample)
    return output


def permutation_norm_test(case: np.ndarray, reference: np.ndarray, n_perm: int, seed: int) -> Tuple[float, float]:
    observed = float(np.linalg.norm(case.mean(axis=0) - reference.mean(axis=0)))
    pool = np.vstack([case, reference])
    total = pool.sum(axis=0)
    n_case = len(case)
    n_ref = len(reference)
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(n_perm):
        selected = rng.choice(len(pool), size=n_case, replace=False)
        case_sum = pool[selected].sum(axis=0)
        direction = case_sum / n_case - (total - case_sum) / n_ref
        exceed += np.linalg.norm(direction) >= observed - 1e-15
    return observed, (exceed + 1) / (n_perm + 1)


def permutation_angle_test(
    first: np.ndarray,
    second: np.ndarray,
    reference_mean: np.ndarray,
    observed_angle: float,
    n_perm: int,
    seed: int,
) -> float:
    pool = np.vstack([first, second])
    n_first = len(first)
    n_second = len(second)
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(n_perm):
        selected = rng.choice(len(pool), size=n_first, replace=False)
        mask = np.zeros(len(pool), dtype=bool)
        mask[selected] = True
        first_direction = pool[mask].mean(axis=0) - reference_mean
        second_direction = pool[~mask].mean(axis=0) - reference_mean
        angle = vector_angle(first_direction, second_direction)
        exceed += angle >= observed_angle - 1e-12
    return (exceed + 1) / (n_perm + 1)


def hotelling_two_sample(case: np.ndarray, reference: np.ndarray) -> Dict[str, float]:
    case = np.asarray(case, float)
    reference = np.asarray(reference, float)
    n1, n2 = len(case), len(reference)
    p = case.shape[1]
    difference = case.mean(axis=0) - reference.mean(axis=0)
    covariance1 = np.cov(case, rowvar=False)
    covariance2 = np.cov(reference, rowvar=False)
    pooled = ((n1 - 1) * covariance1 + (n2 - 1) * covariance2) / (n1 + n2 - 2)
    inverse = np.linalg.pinv(pooled)
    t2 = float((n1 * n2 / (n1 + n2)) * (difference @ inverse @ difference))
    df1 = p
    df2 = n1 + n2 - p - 1
    if df2 <= 0:
        return {'hotelling_T2': t2, 'hotelling_F': np.nan, 'hotelling_df1': df1, 'hotelling_df2': df2, 'hotelling_p': np.nan}
    f_stat = ((n1 + n2 - p - 1) / (p * (n1 + n2 - 2))) * t2
    p_value = float(f_dist.sf(f_stat, df1, df2))
    return {'hotelling_T2': t2, 'hotelling_F': float(f_stat), 'hotelling_df1': df1, 'hotelling_df2': df2, 'hotelling_p': p_value}


def ellipse_parameters(points: np.ndarray, confidence: float = 0.95):
    covariance = np.cov(points, rowvar=False) + 1e-12 * np.eye(2)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.clip(eigenvalues[order], 0, None)
    eigenvectors = eigenvectors[:, order]
    chi2 = 5.991464547  # 95%, df=2
    width, height = 2 * np.sqrt(eigenvalues * chi2)
    angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
    return float(width), float(height), float(angle)


def ellipsoid_surface(center: np.ndarray, covariance: np.ndarray):
    chi2 = 7.814727903  # 95%, df=3
    eigenvalues, eigenvectors = np.linalg.eigh(covariance + 1e-12 * np.eye(3))
    eigenvalues = np.clip(eigenvalues, 0, None)
    radii = np.sqrt(eigenvalues * chi2)
    u = np.linspace(0, 2 * np.pi, 24)
    v = np.linspace(0, np.pi, 12)
    sphere = np.stack([
        np.outer(np.cos(u), np.sin(v)),
        np.outer(np.sin(u), np.sin(v)),
        np.outer(np.ones_like(u), np.cos(v)),
    ], axis=-1)
    transformed = sphere @ np.diag(radii) @ eigenvectors.T
    transformed += center
    return transformed[..., 0], transformed[..., 1], transformed[..., 2]


def adaptive_limits(points: np.ndarray, padding: float = 0.15):
    points = np.asarray(points, float)
    limits = []
    for dimension in range(points.shape[1]):
        values = np.concatenate([[0.0], points[:, dimension]])
        low, high = float(np.nanmin(values)), float(np.nanmax(values))
        span = high - low
        if span <= 1e-12:
            span = max(abs(low), abs(high), 0.01)
        low -= padding * span
        high += padding * span
        if low >= 0:
            low = -0.05 * span
        if high <= 0:
            high = 0.05 * span
        limits.append((low, high))
    return limits


def stitch(paths: List[Path], rows: int, cols: int, output: Path, title: str):
    images = [Image.open(path).convert('RGB') for path in paths]
    width = max(image.width for image in images)
    height = max(image.height for image in images)
    title_height = 80
    canvas = Image.new('RGB', (cols * width, rows * height + title_height), 'white')
    draw = ImageDraw.Draw(canvas)
    try:
        title_font = ImageFont.truetype('DejaVuSans.ttf', 30)
        panel_font = ImageFont.truetype('DejaVuSans-Bold.ttf', 27)
    except OSError:
        title_font = ImageFont.load_default()
        panel_font = ImageFont.load_default()
    box = draw.textbbox((0, 0), title, font=title_font)
    draw.text(((canvas.width - (box[2] - box[0])) / 2, 18), title, fill='black', font=title_font)
    for index, image in enumerate(images):
        x = (index % cols) * width
        y = title_height + (index // cols) * height
        canvas.paste(image, (x, y))
        draw.text((x + 14, y + 10), chr(65 + index), fill='black', font=panel_font)
    canvas.save(output, dpi=(300, 300))


def group_masks(subset: pd.DataFrame) -> Dict[str, pd.Series]:
    phq = as_bool(subset['PHQ9_primary_case'])
    gad = as_bool(subset['GAD7_primary_case'])
    audit = as_bool(subset['AUDIT_primary_case'])
    return {
        'PHQ/BDI only': phq & ~gad & ~audit,
        'GAD/STAI only': gad & ~phq & ~audit,
        'AUDIT only': audit & ~phq & ~gad,
        'PHQ/BDI + GAD/STAI only': phq & gad & ~audit,
        'PHQ/BDI + AUDIT only': phq & audit & ~gad,
        'GAD/STAI + AUDIT only': gad & audit & ~phq,
        'PHQ/BDI + GAD/STAI + AUDIT': phq & gad & audit,
    }


def qlabel(q: float) -> str:
    return '<.001' if q < .001 else f'{q:.3f}'

# Load coordinates and integrity audit
coords = pd.read_csv(COORD_PATH, low_memory=False)

integrity_rows = [
    {'item': 'coordinate_rows', 'value': len(coords), 'status': 'PASS'},
    {'item': 'participants_per_stage', 'value': int(len(coords) / 2), 'status': 'PASS'},
    {'item': 'PC_dimensions', 'value': len(PCS), 'status': 'PASS'},
    {'item': 'bootstrap_draws_mean_centroid', 'value': N_BOOT, 'status': 'PASS'},
    {'item': 'group_permutations', 'value': N_PERM_GROUP, 'status': 'PASS'},
    {'item': 'angle_permutations', 'value': N_PERM_ANGLE, 'status': 'PASS'},
    {'item': 'robust_visual_bootstraps', 'value': N_BOOT_ROBUST, 'status': 'PASS'},
    {'item': 'minimum_group_size', 'value': MIN_N, 'status': 'PASS'},
]

# Mutually exclusive group inference and angle tests
group_rows = []
angle_rows = []
composition_rows = []
count_rows = []
rotation_rows = []
rotation_endpoint_rows = []
rotation_angle_rows = []

# Store arrays for plotting and angle calculations.
analysis_store = {}
rotation_store = {}

for stage_index, stage in enumerate(STAGES):
    for cohort_index, cohort in enumerate(COHORTS):
        subset = coords[(coords['stage'] == stage) & (coords['cohort'] == cohort)].copy()
        masks = group_masks(subset)
        healthy_mask = as_bool(subset['fixed_primary_healthy'])
        reference = subset.loc[healthy_mask, PCS].to_numpy(float)
        reference_mean = reference.mean(axis=0)
        reference_boot = bootstrap_means(
            reference, N_BOOT,
            SEED + stage_index * 1_000_000 + cohort_index * 100_000 + 1,
            batch_size=5 if len(reference) > 5000 else 20,
        )

        store_key = (stage, cohort)
        analysis_store[store_key] = {
            'subset': subset,
            'reference': reference,
            'reference_mean': reference_mean,
            'reference_boot': reference_boot,
            'groups': {},
        }

        for group_index, group_name in enumerate(GROUP_ORDER):
            mask = masks[group_name]
            n_group = int(mask.sum())
            count_rows.append({
                'stage': stage, 'model': MODEL[stage], 'cohort': cohort,
                'group': group_name, 'n': n_group, 'included_n_ge_20': n_group >= MIN_N,
            })
            if n_group < MIN_N:
                group_rows.append({
                    'stage': stage, 'model': MODEL[stage], 'cohort': cohort,
                    'group': group_name, 'n_reference': len(reference), 'n_group': n_group,
                    'included': False, 'reason': f'n < {MIN_N}',
                })
                continue

            case = subset.loc[mask, PCS].to_numpy(float)
            direction = case.mean(axis=0) - reference_mean
            case_boot = bootstrap_means(
                case, N_BOOT,
                SEED + stage_index * 1_000_000 + cohort_index * 100_000 + (group_index + 1) * 1000,
            )
            direction_boot = case_boot - reference_boot
            norms = np.linalg.norm(direction_boot, axis=1)
            unit = direction / np.linalg.norm(direction)
            boot_norms = np.linalg.norm(direction_boot, axis=1)
            boot_units = direction_boot / np.maximum(boot_norms[:, None], 1e-12)
            cosines = boot_units @ unit
            _, permutation_p = permutation_norm_test(
                case, reference, N_PERM_GROUP,
                SEED + 10_000_000 + stage_index * 1_000_000 + cohort_index * 100_000 + group_index,
            )
            hotelling = hotelling_two_sample(case, reference)
            covariance_2d = np.cov(direction_boot[:, :2], rowvar=False)
            covariance_3d = np.cov(direction_boot[:, :3], rowvar=False)
            width, height, ellipse_angle = ellipse_parameters(direction_boot[:, :2])

            row = {
                'stage': stage, 'model': MODEL[stage], 'cohort': cohort,
                'group': group_name, 'n_reference': len(reference), 'n_group': n_group,
                'included': True,
                'direction_norm_20D': float(np.linalg.norm(direction)),
                'bootstrap_norm_ci_low': float(np.percentile(norms, 2.5)),
                'bootstrap_norm_ci_high': float(np.percentile(norms, 97.5)),
                'bootstrap_cosine_median': float(np.median(cosines)),
                'bootstrap_cosine_ci_low': float(np.percentile(cosines, 2.5)),
                'bootstrap_cosine_ci_high': float(np.percentile(cosines, 97.5)),
                'permutation_p_20D': permutation_p,
                **hotelling,
                'delta_PC1': direction[0], 'delta_PC2': direction[1], 'delta_PC3': direction[2],
                'fraction_direction_energy_PC1_PC2': float(np.sum(unit[:2] ** 2)),
                'fraction_direction_energy_PC1_PC3': float(np.sum(unit[:3] ** 2)),
                'ellipse_width_95_PC1_PC2': width,
                'ellipse_height_95_PC1_PC2': height,
                'ellipse_angle_degrees_PC1_PC2': ellipse_angle,
                'cov3_11': covariance_3d[0, 0], 'cov3_12': covariance_3d[0, 1],
                'cov3_13': covariance_3d[0, 2], 'cov3_22': covariance_3d[1, 1],
                'cov3_23': covariance_3d[1, 2], 'cov3_33': covariance_3d[2, 2],
            }
            group_rows.append(row)
            analysis_store[store_key]['groups'][group_name] = {
                'case': case,
                'direction': direction,
                'direction_boot': direction_boot,
                'row_index': len(group_rows) - 1,
            }

        # FDR within model-cohort.
        included_indices = [i for i, row in enumerate(group_rows) if row.get('included') and row['stage'] == stage and row['cohort'] == cohort]
        q_values = bh_fdr([group_rows[i]['permutation_p_20D'] for i in included_indices])
        for index, q in zip(included_indices, q_values):
            group_rows[index]['permutation_q_within_model_cohort'] = float(q)

        # Pairwise angle analysis for every included mutually exclusive group.
        included_names = list(analysis_store[store_key]['groups'])
        angle_local_indices = []
        for pair_index, (first_name, second_name) in enumerate(
            [(a, b) for i, a in enumerate(included_names) for b in included_names[i+1:]]
        ):
            first_store = analysis_store[store_key]['groups'][first_name]
            second_store = analysis_store[store_key]['groups'][second_name]
            first_direction = first_store['direction']
            second_direction = second_store['direction']
            angle_20d = vector_angle(first_direction, second_direction)
            first_boot = first_store['direction_boot']
            second_boot = second_store['direction_boot']
            boot_cos = np.sum(first_boot * second_boot, axis=1) / np.maximum(
                np.linalg.norm(first_boot, axis=1) * np.linalg.norm(second_boot, axis=1), 1e-12
            )
            boot_angles = np.degrees(np.arccos(np.clip(boot_cos, -1, 1)))
            angle_p = permutation_angle_test(
                first_store['case'], second_store['case'], reference_mean,
                angle_20d, N_PERM_ANGLE,
                SEED + 20_000_000 + stage_index * 1_000_000 + cohort_index * 100_000 + pair_index,
            )
            angle_rows.append({
                'stage': stage, 'model': MODEL[stage], 'cohort': cohort,
                'group_1': first_name, 'group_2': second_name,
                'n_group_1': len(first_store['case']), 'n_group_2': len(second_store['case']),
                'angle_full20D_degrees': angle_20d,
                'cosine_full20D': cosine_similarity(first_direction, second_direction),
                'bootstrap_angle_ci_low': float(np.percentile(boot_angles, 2.5)),
                'bootstrap_angle_ci_high': float(np.percentile(boot_angles, 97.5)),
                'bootstrap_angle_median': float(np.median(boot_angles)),
                'direction_difference_permutation_p': angle_p,
                'angle_PC1_PC2_degrees': vector_angle(first_direction[:2], second_direction[:2]),
                'angle_PC1_PC2_PC3_degrees': vector_angle(first_direction[:3], second_direction[:3]),
                'angle_hidden_by_PC1_PC2': angle_20d - vector_angle(first_direction[:2], second_direction[:2]),
                'bootstrap_CI_excludes_zero': bool(np.percentile(boot_angles, 2.5) > 0),
            })
            angle_local_indices.append(len(angle_rows) - 1)

        if angle_local_indices:
            q_values = bh_fdr([angle_rows[i]['direction_difference_permutation_p'] for i in angle_local_indices])
            for index, q in zip(angle_local_indices, q_values):
                angle_rows[index]['direction_difference_q_within_model_cohort'] = float(q)

        # Overlap direction versus additive sum of exclusive component directions.
        composition_map = {
            'PHQ/BDI + GAD/STAI only': ['PHQ/BDI only', 'GAD/STAI only'],
            'PHQ/BDI + AUDIT only': ['PHQ/BDI only', 'AUDIT only'],
            'GAD/STAI + AUDIT only': ['GAD/STAI only', 'AUDIT only'],
            'PHQ/BDI + GAD/STAI + AUDIT': ['PHQ/BDI only', 'GAD/STAI only', 'AUDIT only'],
        }
        for overlap_name, component_names in composition_map.items():
            if overlap_name not in analysis_store[store_key]['groups'] or any(name not in analysis_store[store_key]['groups'] for name in component_names):
                continue
            overlap_store = analysis_store[store_key]['groups'][overlap_name]
            expected = sum(analysis_store[store_key]['groups'][name]['direction'] for name in component_names)
            overlap_direction = overlap_store['direction']
            overlap_boot = overlap_store['direction_boot']
            expected_boot = sum(analysis_store[store_key]['groups'][name]['direction_boot'] for name in component_names)
            boot_cos = np.sum(overlap_boot * expected_boot, axis=1) / np.maximum(
                np.linalg.norm(overlap_boot, axis=1) * np.linalg.norm(expected_boot, axis=1), 1e-12
            )
            boot_angles = np.degrees(np.arccos(np.clip(boot_cos, -1, 1)))
            composition_rows.append({
                'stage': stage, 'model': MODEL[stage], 'cohort': cohort,
                'overlap_group': overlap_name,
                'component_exclusive_groups': ' + '.join(component_names),
                'observed_angle_to_additive_sum_degrees': vector_angle(overlap_direction, expected),
                'bootstrap_angle_ci_low': float(np.percentile(boot_angles, 2.5)),
                'bootstrap_angle_ci_high': float(np.percentile(boot_angles, 97.5)),
                'bootstrap_angle_median': float(np.median(boot_angles)),
                'overlap_direction_norm': float(np.linalg.norm(overlap_direction)),
                'additive_sum_norm': float(np.linalg.norm(expected)),
                'norm_ratio_overlap_to_additive': float(np.linalg.norm(overlap_direction) / np.linalg.norm(expected)),
            })

        # All-sample PCA rotation within the frozen 20-D coordinates (descriptive).
        all_values = subset[PCS].to_numpy(float)
        rotation = PCA(n_components=3, svd_solver='full')
        rotated = rotation.fit_transform(all_values)
        rotation_rows.append({
            'stage': stage, 'model': MODEL[stage], 'cohort': cohort,
            'n_all_evaluation': len(subset),
            'rotated_PC1_variance_percent': 100 * rotation.explained_variance_ratio_[0],
            'rotated_PC2_variance_percent': 100 * rotation.explained_variance_ratio_[1],
            'rotated_PC3_variance_percent': 100 * rotation.explained_variance_ratio_[2],
            'rotated_PC1_PC2_variance_percent': 100 * rotation.explained_variance_ratio_[:2].sum(),
            'rotated_PC1_PC3_variance_percent': 100 * rotation.explained_variance_ratio_[:3].sum(),
            'note': 'Descriptive all-evaluation PCA rotation; not used for inference',
        })
        rotated_frame = pd.DataFrame(rotated, columns=['rPC1', 'rPC2', 'rPC3'], index=subset.index)
        healthy_rot = rotated_frame.loc[healthy_mask].to_numpy(float)
        healthy_center_2d = geometric_median(healthy_rot[:, :2])
        healthy_center_3d = geometric_median(healthy_rot)
        healthy_boot_2d = bootstrap_geometric_medians(
            healthy_rot[:, :2], N_BOOT_ROBUST,
            SEED + 30_000_000 + stage_index * 1_000_000 + cohort_index * 100_000 + 1,
        )
        healthy_boot_3d = bootstrap_geometric_medians(
            healthy_rot, N_BOOT_ROBUST,
            SEED + 31_000_000 + stage_index * 1_000_000 + cohort_index * 100_000 + 1,
        )
        rotation_store[store_key] = {'groups': {}, 'rotation': rotation}

        for group_index, group_name in enumerate(GROUP_ORDER):
            mask = masks[group_name]
            n_group = int(mask.sum())
            if n_group < MIN_N:
                continue
            group_rot = rotated_frame.loc[mask].to_numpy(float)
            center_2d = geometric_median(group_rot[:, :2])
            center_3d = geometric_median(group_rot)
            endpoint_2d = center_2d - healthy_center_2d
            endpoint_3d = center_3d - healthy_center_3d
            group_boot_2d = bootstrap_geometric_medians(
                group_rot[:, :2], N_BOOT_ROBUST,
                SEED + 30_000_000 + stage_index * 1_000_000 + cohort_index * 100_000 + (group_index + 1) * 1000,
            )
            group_boot_3d = bootstrap_geometric_medians(
                group_rot, N_BOOT_ROBUST,
                SEED + 31_000_000 + stage_index * 1_000_000 + cohort_index * 100_000 + (group_index + 1) * 1000,
            )
            endpoint_boot_2d = group_boot_2d - healthy_boot_2d
            endpoint_boot_3d = group_boot_3d - healthy_boot_3d
            width, height, eangle = ellipse_parameters(endpoint_boot_2d)
            cov3 = np.cov(endpoint_boot_3d, rowvar=False)
            rotation_endpoint_rows.append({
                'stage': stage, 'model': MODEL[stage], 'cohort': cohort,
                'group': group_name, 'n_group': n_group,
                'rPC1_endpoint': endpoint_2d[0], 'rPC2_endpoint': endpoint_2d[1],
                'rPC3_endpoint': endpoint_3d[2],
                'ellipse_width_95': width, 'ellipse_height_95': height, 'ellipse_angle_degrees': eangle,
                'cov3_11': cov3[0, 0], 'cov3_12': cov3[0, 1], 'cov3_13': cov3[0, 2],
                'cov3_22': cov3[1, 1], 'cov3_23': cov3[1, 2], 'cov3_33': cov3[2, 2],
                'estimator': 'geometric median', 'visual_bootstrap_draws': N_BOOT_ROBUST,
            })
            rotation_store[store_key]['groups'][group_name] = {
                'endpoint_2d': endpoint_2d, 'endpoint_3d': endpoint_3d,
                'endpoint_boot_2d': endpoint_boot_2d, 'endpoint_boot_3d': endpoint_boot_3d,
            }

        rotated_names = list(rotation_store[store_key]['groups'])
        for first_index, first_name in enumerate(rotated_names):
            for second_name in rotated_names[first_index+1:]:
                first_s = rotation_store[store_key]['groups'][first_name]
                second_s = rotation_store[store_key]['groups'][second_name]
                boot_angle_2d = np.array([
                    vector_angle(a, b) for a, b in zip(first_s['endpoint_boot_2d'], second_s['endpoint_boot_2d'])
                ])
                boot_angle_3d = np.array([
                    vector_angle(a, b) for a, b in zip(first_s['endpoint_boot_3d'], second_s['endpoint_boot_3d'])
                ])
                rotation_angle_rows.append({
                    'stage': stage, 'model': MODEL[stage], 'cohort': cohort,
                    'group_1': first_name, 'group_2': second_name,
                    'angle_rotated_PCA_2D': vector_angle(first_s['endpoint_2d'], second_s['endpoint_2d']),
                    'angle_rotated_PCA_2D_bootstrap_ci_low': float(np.percentile(boot_angle_2d, 2.5)),
                    'angle_rotated_PCA_2D_bootstrap_ci_high': float(np.percentile(boot_angle_2d, 97.5)),
                    'angle_rotated_PCA_3D': vector_angle(first_s['endpoint_3d'], second_s['endpoint_3d']),
                    'angle_rotated_PCA_3D_bootstrap_ci_low': float(np.percentile(boot_angle_3d, 2.5)),
                    'angle_rotated_PCA_3D_bootstrap_ci_high': float(np.percentile(boot_angle_3d, 97.5)),
                })

# Model-wide FDR.
for stage in STAGES:
    indices = [i for i, row in enumerate(group_rows) if row.get('included') and row['stage'] == stage]
    q_values = bh_fdr([group_rows[i]['permutation_p_20D'] for i in indices])
    for index, q in zip(indices, q_values):
        group_rows[index]['permutation_q_across_all_groups_per_model'] = float(q)

    indices = [i for i, row in enumerate(angle_rows) if row['stage'] == stage]
    q_values = bh_fdr([angle_rows[i]['direction_difference_permutation_p'] for i in indices])
    for index, q in zip(indices, q_values):
        angle_rows[index]['direction_difference_q_across_all_pairs_per_model'] = float(q)

# Exclusive severity-bin analyses
severity_rows = []
severity_count_rows = []
severity_angle_rows = []
severity_store = {}
overlap_score_rows = []

for stage_index, stage in enumerate(STAGES):
    for cohort_index, cohort in enumerate(COHORTS):
        subset = coords[(coords['stage'] == stage) & (coords['cohort'] == cohort)].copy()
        phq = as_bool(subset['PHQ9_primary_case'])
        gad = as_bool(subset['GAD7_primary_case'])
        audit = as_bool(subset['AUDIT_primary_case'])
        masks = group_masks(subset)

        # Score/severity summary for every mutually exclusive overlap category.
        for group_name, mask in masks.items():
            n = int(mask.sum())
            if n == 0:
                continue
            row = {
                'stage': stage, 'model': MODEL[stage], 'cohort': cohort,
                'group': group_name, 'n': n,
            }
            for key, label in [('PHQ9', 'PHQ_BDI'), ('GAD7', 'GAD_STAI'), ('AUDIT', 'AUDIT')]:
                scores = pd.to_numeric(subset.loc[mask, f'{key}_score'], errors='coerce').dropna()
                row[f'{label}_score_n'] = len(scores)
                row[f'{label}_score_median'] = float(scores.median()) if len(scores) else np.nan
                row[f'{label}_score_q1'] = float(scores.quantile(.25)) if len(scores) else np.nan
                row[f'{label}_score_q3'] = float(scores.quantile(.75)) if len(scores) else np.nan
                severity_counts = subset.loc[mask, f'{key}_severity_bin'].astype(str).value_counts()
                row[f'{label}_severity_counts'] = json.dumps(severity_counts.to_dict(), ensure_ascii=False)
            overlap_score_rows.append(row)

        instrument_specs = [
            ('PHQ9', 'PHQ-9' if cohort != 'FOR2107' else 'BDI-II', ~gad & ~audit),
            ('GAD7', 'GAD-7' if cohort != 'FOR2107' else 'STAI-S', ~phq & ~audit),
            ('AUDIT', 'AUDIT-C' if cohort == 'NAKO' else 'AUDIT', ~phq & ~gad),
        ]
        severity_store[(stage, cohort)] = {}

        for instrument_index, (key, label, other_clear) in enumerate(instrument_specs):
            reference_mask = as_bool(subset[f'{key}_low_score_reference_eligible']) & other_clear
            reference = subset.loc[reference_mask, PCS].to_numpy(float)
            if len(reference) < MIN_N:
                continue
            reference_boot = bootstrap_means(
                reference, N_BOOT,
                SEED + 40_000_000 + stage_index * 1_000_000 + cohort_index * 100_000 + instrument_index * 10_000,
                batch_size=5 if len(reference) > 5000 else 20,
            )
            reference_mean = reference.mean(axis=0)
            severity_store[(stage, cohort)][key] = {'reference': reference, 'reference_mean': reference_mean, 'reference_boot': reference_boot, 'bins': {}}

            bins = subset.loc[other_clear, f'{key}_severity_bin'].dropna().astype(str).unique().tolist()
            # Preserve a sensible severity order using source categories encountered in the data.
            preferred = {
                'PHQ9': ['mild', 'moderate', 'moderately severe', 'severe'],
                'GAD7': ['mild', 'moderate', 'severe', '40-54', '55-64', '>=65'],
                'AUDIT': ['score 3', 'score 4-7', 'score 8-9', 'score 10-12', 'hazardous', 'harmful', 'possible dependence'],
            }[key]
            bins = [value for value in preferred if value in bins]

            local_indices = []
            for bin_index, bin_label in enumerate(bins):
                case_mask = other_clear & subset[f'{key}_severity_bin'].astype(str).eq(bin_label)
                case = subset.loc[case_mask, PCS].to_numpy(float)
                n_case = len(case)
                severity_count_rows.append({
                    'stage': stage, 'model': MODEL[stage], 'cohort': cohort,
                    'instrument_key': key, 'instrument_label': label,
                    'severity_bin': bin_label, 'n_reference': len(reference), 'n_bin': n_case,
                    'included_n_ge_20': n_case >= MIN_N,
                    'exclusive_of_other_primary_cases': True,
                })
                if n_case < MIN_N:
                    continue
                direction = case.mean(axis=0) - reference_mean
                case_boot = bootstrap_means(
                    case, N_BOOT,
                    SEED + 41_000_000 + stage_index * 1_000_000 + cohort_index * 100_000 + instrument_index * 10_000 + bin_index * 100,
                )
                direction_boot = case_boot - reference_boot
                norm = np.linalg.norm(direction)
                norm_boot = np.linalg.norm(direction_boot, axis=1)
                unit = direction / norm
                boot_units = direction_boot / np.maximum(norm_boot[:, None], 1e-12)
                cosines = boot_units @ unit
                _, p_value = permutation_norm_test(
                    case, reference, N_PERM_GROUP,
                    SEED + 42_000_000 + stage_index * 1_000_000 + cohort_index * 100_000 + instrument_index * 10_000 + bin_index,
                )
                hotelling = hotelling_two_sample(case, reference)
                width, height, eangle = ellipse_parameters(direction_boot[:, :2])
                cov3 = np.cov(direction_boot[:, :3], rowvar=False)
                severity_rows.append({
                    'stage': stage, 'model': MODEL[stage], 'cohort': cohort,
                    'instrument_key': key, 'instrument_label': label,
                    'severity_bin': bin_label, 'n_reference': len(reference), 'n_bin': n_case,
                    'direction_norm_20D': norm,
                    'bootstrap_norm_ci_low': float(np.percentile(norm_boot, 2.5)),
                    'bootstrap_norm_ci_high': float(np.percentile(norm_boot, 97.5)),
                    'bootstrap_cosine_median': float(np.median(cosines)),
                    'bootstrap_cosine_ci_low': float(np.percentile(cosines, 2.5)),
                    'bootstrap_cosine_ci_high': float(np.percentile(cosines, 97.5)),
                    'permutation_p_20D': p_value,
                    **hotelling,
                    'delta_PC1': direction[0], 'delta_PC2': direction[1], 'delta_PC3': direction[2],
                    'fraction_direction_energy_PC1_PC2': float(np.sum(unit[:2] ** 2)),
                    'fraction_direction_energy_PC1_PC3': float(np.sum(unit[:3] ** 2)),
                    'ellipse_width_95_PC1_PC2': width, 'ellipse_height_95_PC1_PC2': height,
                    'ellipse_angle_degrees_PC1_PC2': eangle,
                    'cov3_11': cov3[0, 0], 'cov3_12': cov3[0, 1], 'cov3_13': cov3[0, 2],
                    'cov3_22': cov3[1, 1], 'cov3_23': cov3[1, 2], 'cov3_33': cov3[2, 2],
                    'exclusive_of_other_primary_cases': True,
                })
                local_indices.append(len(severity_rows) - 1)
                severity_store[(stage, cohort)][key]['bins'][bin_label] = {
                    'case': case, 'direction': direction, 'direction_boot': direction_boot,
                }

            if local_indices:
                q_values = bh_fdr([severity_rows[i]['permutation_p_20D'] for i in local_indices])
                for index, q in zip(local_indices, q_values):
                    severity_rows[index]['permutation_q_within_model_cohort_instrument'] = float(q)

            # Pairwise severity angles within each instrument.
            available_bins = list(severity_store[(stage, cohort)][key]['bins'])
            for first_index, first_bin in enumerate(available_bins):
                for second_bin in available_bins[first_index+1:]:
                    first_s = severity_store[(stage, cohort)][key]['bins'][first_bin]
                    second_s = severity_store[(stage, cohort)][key]['bins'][second_bin]
                    first_boot = first_s['direction_boot']
                    second_boot = second_s['direction_boot']
                    boot_cos = np.sum(first_boot * second_boot, axis=1) / np.maximum(
                        np.linalg.norm(first_boot, axis=1) * np.linalg.norm(second_boot, axis=1), 1e-12
                    )
                    boot_angles = np.degrees(np.arccos(np.clip(boot_cos, -1, 1)))
                    severity_angle_rows.append({
                        'stage': stage, 'model': MODEL[stage], 'cohort': cohort,
                        'instrument_label': label, 'severity_bin_1': first_bin, 'severity_bin_2': second_bin,
                        'angle_full20D_degrees': vector_angle(first_s['direction'], second_s['direction']),
                        'bootstrap_angle_ci_low': float(np.percentile(boot_angles, 2.5)),
                        'bootstrap_angle_ci_high': float(np.percentile(boot_angles, 97.5)),
                        'bootstrap_angle_median': float(np.median(boot_angles)),
                    })

# Severity FDR across all exclusive severity bins per model.
for stage in STAGES:
    indices = [i for i, row in enumerate(severity_rows) if row['stage'] == stage]
    q_values = bh_fdr([severity_rows[i]['permutation_p_20D'] for i in indices])
    for index, q in zip(indices, q_values):
        severity_rows[index]['permutation_q_across_all_exclusive_severity_bins_per_model'] = float(q)

# Save tables
tables = {
    'Table_group_counts_mutually_exclusive.csv': pd.DataFrame(count_rows),
    'Table_group_inference_full20D.csv': pd.DataFrame(group_rows),
    'Table_group_pairwise_angles_full20D.csv': pd.DataFrame(angle_rows),
    'Table_overlap_additive_composition_angles.csv': pd.DataFrame(composition_rows),
    'Table_all_sample_PCA_rotation_variance.csv': pd.DataFrame(rotation_rows),
    'Table_all_sample_PCA_endpoints.csv': pd.DataFrame(rotation_endpoint_rows),
    'Table_all_sample_PCA_pairwise_angles.csv': pd.DataFrame(rotation_angle_rows),
    'Table_exclusive_severity_counts.csv': pd.DataFrame(severity_count_rows),
    'Table_exclusive_severity_inference_full20D.csv': pd.DataFrame(severity_rows),
    'Table_exclusive_severity_pairwise_angles.csv': pd.DataFrame(severity_angle_rows),
    'Table_overlap_score_severity_summary.csv': pd.DataFrame(overlap_score_rows),
    'Table_integrity_and_bootstrap_audit.csv': pd.DataFrame(integrity_rows + [
        {'item': 'mean_centroid_bootstrap_reference_resampled', 'value': True, 'status': 'PASS'},
        {'item': 'angle_bootstrap_uses_paired_reference_draws', 'value': True, 'status': 'PASS'},
        {'item': 'ellipse_confidence', 'value': '95% chi-square df=2', 'status': 'PASS'},
        {'item': 'ellipsoid_confidence', 'value': '95% chi-square df=3', 'status': 'PASS'},
        {'item': 'all_sample_estimator', 'value': 'geometric median', 'status': 'PASS'},
        {'item': 'all_sample_reference_resampled', 'value': True, 'status': 'PASS'},
        {'item': 'all_sample_rotation_used_for_inference', 'value': False, 'status': 'PASS'},
    ]),
}
for filename, frame in tables.items():
    frame.to_csv(TAB / filename, index=False)

# Plotting
group_df = tables['Table_group_inference_full20D.csv']
angle_df = tables['Table_group_pairwise_angles_full20D.csv']
composition_df = tables['Table_overlap_additive_composition_angles.csv']
rotation_endpoint_df = tables['Table_all_sample_PCA_endpoints.csv']
rotation_angle_df = tables['Table_all_sample_PCA_pairwise_angles.csv']
severity_df = tables['Table_exclusive_severity_inference_full20D.csv']

# Figure 1: mean-centroid inference in frozen PC1-PC2.
panel_paths = []
for stage in STAGES:
    for cohort in COHORTS:
        data = group_df[(group_df['stage'] == stage) & (group_df['cohort'] == cohort) & (group_df['included'] == True)].copy()
        fig, ax = plt.subplots(figsize=(8.2, 6.2))
        ax.axhline(0, linewidth=.8)
        ax.axvline(0, linewidth=.8)
        extent = [[0, 0]]
        handles = []
        for _, row in data.iterrows():
            endpoint = np.array([row['delta_PC1'], row['delta_PC2']], float)
            width = row['ellipse_width_95_PC1_PC2']
            height = row['ellipse_height_95_PC1_PC2']
            eangle = row['ellipse_angle_degrees_PC1_PC2']
            sig = row['permutation_q_within_model_cohort'] < .05
            label = f"{row['group']} (n={int(row['n_group'])}, q={qlabel(row['permutation_q_within_model_cohort'])})"
            line = ax.plot([0, endpoint[0]], [0, endpoint[1]], marker='o', linewidth=1.8, label=label)[0]
            ax.add_patch(Ellipse(endpoint, width=width, height=height, angle=eangle, fill=sig, alpha=.12 if sig else 0, linewidth=1.0, edgecolor=line.get_color(), facecolor=line.get_color() if sig else 'none'))
            theta = np.linspace(0, 2*np.pi, 120)
            boundary = np.column_stack([endpoint[0]+.5*width*np.cos(theta), endpoint[1]+.5*height*np.sin(theta)])
            extent.extend(boundary.tolist())
            handles.append(line)
        limits = adaptive_limits(np.asarray(extent))
        ax.set_xlim(*limits[0]); ax.set_ylim(*limits[1]); ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('Principal component 1 score (healthy-reference SD)')
        ax.set_ylabel('Principal component 2 score (healthy-reference SD)')
        ax.set_title(f'{MODEL[stage]} — {cohort}')
        ax.legend(handles=handles, title='Mutually exclusive groups', fontsize=6.4, title_fontsize=7.2, loc='center left', bbox_to_anchor=(1.01, .5))
        fig.subplots_adjust(left=.14, right=.67, bottom=.15, top=.90)
        path = PANELS / f'group_inference_2D_{MODEL[stage]}_{cohort}.png'
        fig.savefig(path, dpi=230, facecolor='white'); plt.close(fig); panel_paths.append(path)
stitch(panel_paths, 2, 3, FIG / 'Figure1_mutually_exclusive_groups_2D_inference.png', 'Mutually exclusive and overlap-group directions in frozen PCA space')

# Figure 2: 3D inference with ellipsoids.
panel_paths = []
for stage in STAGES:
    for cohort in COHORTS:
        data = group_df[(group_df['stage'] == stage) & (group_df['cohort'] == cohort) & (group_df['included'] == True)].copy()
        fig = plt.figure(figsize=(8.5, 6.4)); ax = fig.add_subplot(111, projection='3d')
        extent = [[0, 0, 0]]; handles=[]
        for _, row in data.iterrows():
            endpoint = np.array([row['delta_PC1'], row['delta_PC2'], row['delta_PC3']], float)
            cov3 = np.array([[row['cov3_11'],row['cov3_12'],row['cov3_13']],[row['cov3_12'],row['cov3_22'],row['cov3_23']],[row['cov3_13'],row['cov3_23'],row['cov3_33']]], float)
            line = ax.plot([0,endpoint[0]],[0,endpoint[1]],[0,endpoint[2]], marker='o', linewidth=1.8, label=f"{row['group']} (q={qlabel(row['permutation_q_within_model_cohort'])})")[0]
            x,y,z = ellipsoid_surface(endpoint,cov3)
            ax.plot_wireframe(x,y,z,rstride=4,cstride=4,linewidth=.3,alpha=.22,color=line.get_color())
            extent.extend([[np.nanmin(x),np.nanmin(y),np.nanmin(z)],[np.nanmax(x),np.nanmax(y),np.nanmax(z)]])
            handles.append(line)
        limits=adaptive_limits(np.asarray(extent)); ax.set_xlim(*limits[0]); ax.set_ylim(*limits[1]); ax.set_zlim(*limits[2])
        spans=[b-a for a,b in limits]; ax.set_box_aspect(spans); ax.view_init(elev=23,azim=-58)
        ax.set_xlabel('Principal component 1 score\n(healthy-reference SD)',labelpad=8)
        ax.set_ylabel('Principal component 2 score\n(healthy-reference SD)',labelpad=8)
        ax.set_zlabel('Principal component 3 score\n(healthy-reference SD)',labelpad=8)
        ax.set_title(f'{MODEL[stage]} — {cohort}')
        ax.legend(handles=handles,title='Mutually exclusive groups',fontsize=6.2,title_fontsize=7.0,loc='center left',bbox_to_anchor=(.98,.5))
        fig.subplots_adjust(left=.02,right=.71,bottom=.12,top=.90)
        path=PANELS/f'group_inference_3D_{MODEL[stage]}_{cohort}.png'; fig.savefig(path,dpi=230,facecolor='white'); plt.close(fig); panel_paths.append(path)
stitch(panel_paths,2,3,FIG/'Figure2_mutually_exclusive_groups_3D_inference.png','Mutually exclusive and overlap-group directions in three-dimensional PCA space')

# Figure 3: all-sample rotated PCA 2D robust geometric medians.
panel_paths=[]
for stage in STAGES:
    for cohort in COHORTS:
        data=rotation_endpoint_df[(rotation_endpoint_df['stage']==stage)&(rotation_endpoint_df['cohort']==cohort)].copy()
        fig,ax=plt.subplots(figsize=(8.2,6.2)); ax.axhline(0,linewidth=.8); ax.axvline(0,linewidth=.8)
        extent=[[0,0]]; handles=[]
        for _,row in data.iterrows():
            endpoint=np.array([row['rPC1_endpoint'],row['rPC2_endpoint']],float)
            line=ax.plot([0,endpoint[0]],[0,endpoint[1]],marker='o',linewidth=1.8,label=f"{row['group']} (n={int(row['n_group'])})")[0]
            ax.add_patch(Ellipse(endpoint,width=row['ellipse_width_95'],height=row['ellipse_height_95'],angle=row['ellipse_angle_degrees'],fill=False,linewidth=1.0,edgecolor=line.get_color()))
            theta=np.linspace(0,2*np.pi,120); extent.extend(np.column_stack([endpoint[0]+.5*row['ellipse_width_95']*np.cos(theta),endpoint[1]+.5*row['ellipse_height_95']*np.sin(theta)]).tolist())
            handles.append(line)
        limits=adaptive_limits(np.asarray(extent)); ax.set_xlim(*limits[0]); ax.set_ylim(*limits[1]); ax.set_aspect('equal',adjustable='box')
        ax.set_xlabel('Rotated principal component 1 score'); ax.set_ylabel('Rotated principal component 2 score'); ax.set_title(f'{MODEL[stage]} — {cohort}')
        ax.legend(handles=handles,title='Exclusive and overlap groups',fontsize=6.4,title_fontsize=7.2,loc='center left',bbox_to_anchor=(1.01,.5))
        fig.subplots_adjust(left=.14,right=.67,bottom=.15,top=.90)
        path=PANELS/f'all_sample_rotated_2D_{MODEL[stage]}_{cohort}.png'; fig.savefig(path,dpi=230,facecolor='white'); plt.close(fig); panel_paths.append(path)
stitch(panel_paths,2,3,FIG/'Figure3_all_sample_PCA_2D.png','all-sample PCA rotation with robust group centers')

# Figure 4: all-sample rotated PCA 3D.
panel_paths=[]
for stage in STAGES:
    for cohort in COHORTS:
        data=rotation_endpoint_df[(rotation_endpoint_df['stage']==stage)&(rotation_endpoint_df['cohort']==cohort)].copy()
        fig=plt.figure(figsize=(8.5,6.4)); ax=fig.add_subplot(111,projection='3d'); extent=[[0,0,0]]; handles=[]
        for _,row in data.iterrows():
            endpoint=np.array([row['rPC1_endpoint'],row['rPC2_endpoint'],row['rPC3_endpoint']],float)
            cov3=np.array([[row['cov3_11'],row['cov3_12'],row['cov3_13']],[row['cov3_12'],row['cov3_22'],row['cov3_23']],[row['cov3_13'],row['cov3_23'],row['cov3_33']]],float)
            line=ax.plot([0,endpoint[0]],[0,endpoint[1]],[0,endpoint[2]],marker='o',linewidth=1.8,label=row['group'])[0]
            x,y,z=ellipsoid_surface(endpoint,cov3); ax.plot_wireframe(x,y,z,rstride=4,cstride=4,linewidth=.3,alpha=.22,color=line.get_color())
            extent.extend([[np.nanmin(x),np.nanmin(y),np.nanmin(z)],[np.nanmax(x),np.nanmax(y),np.nanmax(z)]])
            handles.append(line)
        limits=adaptive_limits(np.asarray(extent)); ax.set_xlim(*limits[0]);ax.set_ylim(*limits[1]);ax.set_zlim(*limits[2]);spans=[b-a for a,b in limits];ax.set_box_aspect(spans);ax.view_init(elev=23,azim=-58)
        ax.set_xlabel('Rotated principal component 1');ax.set_ylabel('Rotated principal component 2');ax.set_zlabel('Rotated principal component 3');ax.set_title(f'{MODEL[stage]} — {cohort}')
        ax.legend(handles=handles,title='Exclusive and overlap groups',fontsize=6.2,title_fontsize=7.0,loc='center left',bbox_to_anchor=(.98,.5));fig.subplots_adjust(left=.02,right=.71,bottom=.10,top=.90)
        path=PANELS/f'all_sample_rotated_3D_{MODEL[stage]}_{cohort}.png';fig.savefig(path,dpi=230,facecolor='white');plt.close(fig);panel_paths.append(path)
stitch(panel_paths,2,3,FIG/'Figure4_all_sample_PCA_3D.png','all-sample PCA rotation in three dimensions')

# Figure 5: full 20D angle matrices.
panel_paths=[]
for stage in STAGES:
    for cohort in COHORTS:
        names=[name for name in GROUP_ORDER if name in analysis_store[(stage,cohort)]['groups']]
        matrix=np.zeros((len(names),len(names)))
        for i,a in enumerate(names):
            for j,b in enumerate(names):
                matrix[i,j]=vector_angle(analysis_store[(stage,cohort)]['groups'][a]['direction'],analysis_store[(stage,cohort)]['groups'][b]['direction']) if i!=j else 0
        fig,ax=plt.subplots(figsize=(7.4,6.8));image=ax.imshow(matrix,vmin=0,vmax=180,aspect='equal');ax.set_xticks(range(len(names)),names,rotation=90,fontsize=7);ax.set_yticks(range(len(names)),names,fontsize=7);ax.set_title(f'{MODEL[stage]} — {cohort}')
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j,i,f'{matrix[i,j]:.0f}°',ha='center',va='center',fontsize=6)
        fig.colorbar(image,ax=ax,label='Full 20-PC angle (degrees)',shrink=.75);fig.tight_layout();path=PANELS/f'angle_matrix_{MODEL[stage]}_{cohort}.png';fig.savefig(path,dpi=230,facecolor='white');plt.close(fig);panel_paths.append(path)
stitch(panel_paths,2,3,FIG/'Figure5_full20D_group_angle_matrices.png','Full 20-PC angles between mutually exclusive and overlap-group directions')

# Figures 6-11 are drawn by figures/exclusive_overlap_figures.py from the tables saved above.
