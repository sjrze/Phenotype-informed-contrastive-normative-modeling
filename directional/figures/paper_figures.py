#!/usr/bin/env python3
"""
Main and supplementary PCA/direction figures from the result tables in $CNM_DIRECTIONAL_DIR.

Does not rerun any inference.
"""
from __future__ import annotations

import json
import shutil
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(os.environ.get("CNM_DIRECTIONAL_DIR", "<CNM_DIRECTIONAL_DIR>"))
SOURCE = ROOT / "source_results"
TABLES = ROOT / "tables"
MAIN = ROOT / "figures" / "main"
SUPP = ROOT / "figures" / "supplementary"
PANELS = ROOT / "panels"

for folder in [MAIN, SUPP, PANELS]:
    folder.mkdir(parents=True, exist_ok=True)

MODEL = {"A_latent": "CNM", "B_latent": "DNM"}
STAGES = ["A_latent", "B_latent"]
COHORTS = ["UKB", "NAKO", "FOR2107"]

pca_ev = pd.read_csv(SOURCE / "pca_explained_variance.csv")
primary_directions = pd.read_csv(SOURCE / "primary_multivariate_directions.csv")
primary_boot = pd.read_csv(TABLES / "Table_primary_arrow_bootstrap_visual.csv")
primary_inference = pd.read_csv(TABLES / "Table_primary_full20D_bootstrap_permutation.csv")
severity = pd.read_csv(TABLES / "Table_all_instrument_severity_bootstrap_permutation.csv")
exact_validation = pd.read_csv(TABLES / "Table_exact_cross_cohort_validation.csv")
pca_geometry = pd.read_csv(TABLES / "Table_PCA_geometry_summary.csv")
age_alignment = pd.read_csv(TABLES / "Table_PC1_age_alignment.csv")
cka = pd.read_csv(TABLES / "Table_CNM_DNM_linear_CKA.csv")
severity_coefficients = pd.read_csv(TABLES / "Table_all_severity_20PC_direction_coefficients.csv")
direction_similarity = pd.read_csv(TABLES / "Table_tested_direction_cosine_similarity.csv")

variance_lookup = {
    (row.stage, int(row.pc)): float(row.explained_variance_ratio)
    for row in pca_ev.itertuples()
}


def q_text(value: float) -> str:
    return "<.001" if float(value) < 0.001 else f"{float(value):.3f}"


def axis_label(pc: int, normalized: bool) -> str:
    if normalized:
        return f"Principal component {pc} direction coefficient"
    return f"Principal component {pc} score\n(healthy-reference SD)"


def adaptive_limits(points: np.ndarray, padding: float = 0.15):
    points = np.asarray(points, float)
    limits = []
    for dimension in range(points.shape[1]):
        values = np.concatenate([[0.0], points[:, dimension]])
        low = float(np.nanmin(values))
        high = float(np.nanmax(values))
        span = high - low
        if span <= 1e-12:
            span = max(abs(low), abs(high), 0.01)
        low -= padding * span
        high += padding * span
        if low >= 0:
            low = -0.06 * span
        if high <= 0:
            high = 0.06 * span
        limits.append((low, high))
    return limits


def format_3d(ax, points: np.ndarray, normalized: bool):
    limits = adaptive_limits(points)
    ax.set_xlim(*limits[0])
    ax.set_ylim(*limits[1])
    ax.set_zlim(*limits[2])
    spans = [upper - lower for lower, upper in limits]
    ax.set_box_aspect(spans)
    ax.view_init(elev=23, azim=-58)
    formatter = FormatStrFormatter(
        "%.2f" if normalized or max(spans) >= 0.12 else "%.3f"
    )
    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axis.set_major_locator(MaxNLocator(nbins=4))
        axis.set_major_formatter(formatter)
        axis.set_tick_params(labelsize=8, pad=1)
    ax.set_xlabel(axis_label(1, normalized), labelpad=9)
    ax.set_ylabel(axis_label(2, normalized), labelpad=9)
    ax.set_zlabel(axis_label(3, normalized), labelpad=9)


def covariance_from_row(row) -> np.ndarray:
    return np.array(
        [
            [row["cov_11"], row["cov_12"], row["cov_13"]],
            [row["cov_12"], row["cov_22"], row["cov_23"]],
            [row["cov_13"], row["cov_23"], row["cov_33"]],
        ],
        dtype=float,
    )


def ellipsoid_surface(center: np.ndarray, covariance: np.ndarray):
    chi2_95 = 7.814727903
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.clip(eigenvalues, 0, None)
    radii = np.sqrt(eigenvalues * chi2_95)
    u = np.linspace(0, 2 * np.pi, 24)
    v = np.linspace(0, np.pi, 12)
    sphere = np.stack(
        [
            np.outer(np.cos(u), np.sin(v)),
            np.outer(np.sin(u), np.sin(v)),
            np.outer(np.ones_like(u), np.cos(v)),
        ],
        axis=-1,
    )
    transformed = sphere @ np.diag(radii) @ eigenvectors.T
    transformed += center
    return transformed[..., 0], transformed[..., 1], transformed[..., 2]


def ellipse_parameters(covariance: np.ndarray):
    chi2_95 = 5.991464547
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.clip(eigenvalues[order], 0, None)
    eigenvectors = eigenvectors[:, order]
    angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
    width, height = 2 * np.sqrt(eigenvalues * chi2_95)
    return width, height, angle


def stitch(paths, rows, cols, output, title):
    images = [Image.open(path).convert("RGB") for path in paths]
    width = max(image.width for image in images)
    height = max(image.height for image in images)
    title_height = 82
    canvas = Image.new("RGB", (cols * width, rows * height + title_height), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        title_font = ImageFont.truetype("DejaVuSans.ttf", 31)
        panel_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 28)
    except OSError:
        title_font = ImageFont.load_default()
        panel_font = ImageFont.load_default()
    box = draw.textbbox((0, 0), title, font=title_font)
    draw.text(
        ((canvas.width - (box[2] - box[0])) / 2, 20),
        title,
        fill="black",
        font=title_font,
    )
    for index, image in enumerate(images):
        x = (index % cols) * width
        y = title_height + (index // cols) * height
        canvas.paste(image, (x, y))
        draw.text((x + 16, y + 12), chr(65 + index), fill="black", font=panel_font)
    canvas.save(output, dpi=(300, 300))


def save_panel(fig, path: Path):
    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)


def primary_3d(normalized: bool, bootstrap: bool, filename: str, title: str):
    paths = []
    for stage in STAGES:
        for cohort in COHORTS:
            data = primary_boot[
                (primary_boot["stage"] == stage)
                & (primary_boot["cohort"] == cohort)
            ]
            points = []
            extents = []
            fig = plt.figure(figsize=(7.4, 6.0))
            ax = fig.add_subplot(111, projection="3d")
            ax.scatter([0], [0], [0], marker="+", s=95)

            for _, row in data.iterrows():
                raw = np.array(
                    [row["delta_PC1"], row["delta_PC2"], row["delta_PC3"]],
                    float,
                )
                endpoint = raw / np.linalg.norm(raw) if normalized else raw
                line = ax.plot(
                    [0, endpoint[0]],
                    [0, endpoint[1]],
                    [0, endpoint[2]],
                    marker="o",
                    markersize=6,
                    linewidth=2,
                    label=row["instrument_label"],
                )[0]
                points.append(endpoint)
                if bootstrap and not normalized:
                    x, y, z = ellipsoid_surface(raw, covariance_from_row(row))
                    ax.plot_wireframe(
                        x,
                        y,
                        z,
                        rstride=3,
                        cstride=3,
                        linewidth=0.45,
                        alpha=0.32,
                        color=line.get_color(),
                    )
                    extents.extend(
                        [
                            [np.nanmin(x), np.nanmin(y), np.nanmin(z)],
                            [np.nanmax(x), np.nanmax(y), np.nanmax(z)],
                        ]
                    )

            axis_points = np.asarray(points)
            if extents:
                axis_points = np.vstack([axis_points, np.asarray(extents)])
            format_3d(ax, axis_points, normalized)
            ax.set_title(f"{MODEL[stage]} — {cohort}", pad=12)
            ax.legend(title="Instrument", fontsize=8, title_fontsize=8)
            fig.subplots_adjust(left=0.03, right=0.95, bottom=0.16, top=0.90)
            path = PANELS / f"{filename}_{MODEL[stage]}_{cohort}.png"
            save_panel(fig, path)
            paths.append(path)

    stitch(paths, 2, 3, SUPP / f"{filename}.png", title)


def severity_3d(normalized: bool, bootstrap: bool, filename: str, title: str):
    markers = {
        "PHQ-9": "o",
        "GAD-7": "s",
        "AUDIT": "^",
        "AUDIT-C": "^",
        "BDI-II": "o",
        "STAI-S": "s",
    }
    paths = []
    for stage in STAGES:
        for cohort in COHORTS:
            data = severity[
                (severity["stage"] == stage)
                & (severity["cohort"] == cohort)
            ]
            points = []
            extents = []
            fig = plt.figure(figsize=(8.2, 6.1))
            ax = fig.add_subplot(111, projection="3d")
            ax.scatter([0], [0], [0], marker="+", s=95)
            colors = {}
            handles = []

            for instrument in data["instrument_label"].drop_duplicates():
                block = data[
                    data["instrument_label"] == instrument
                ].sort_values("severity_order")
                for _, row in block.iterrows():
                    raw = np.array(
                        [row["delta_PC1"], row["delta_PC2"], row["delta_PC3"]],
                        float,
                    )
                    endpoint = raw / np.linalg.norm(raw) if normalized else raw
                    label = f"{instrument} — {row['severity_bin']}"
                    marker = markers[instrument]
                    if instrument not in colors:
                        line = ax.plot(
                            [0, endpoint[0]],
                            [0, endpoint[1]],
                            [0, endpoint[2]],
                            marker=marker,
                            markersize=5,
                            linewidth=1.7,
                            label=label,
                        )[0]
                        colors[instrument] = line.get_color()
                    else:
                        line = ax.plot(
                            [0, endpoint[0]],
                            [0, endpoint[1]],
                            [0, endpoint[2]],
                            marker=marker,
                            markersize=5,
                            linewidth=1.7,
                            color=colors[instrument],
                            label=label,
                        )[0]
                    points.append(endpoint)
                    handles.append(line)
                    if bootstrap and not normalized:
                        x, y, z = ellipsoid_surface(raw, covariance_from_row(row))
                        ax.plot_wireframe(
                            x,
                            y,
                            z,
                            rstride=4,
                            cstride=4,
                            linewidth=0.30,
                            alpha=0.22,
                            color=line.get_color(),
                        )
                        extents.extend(
                            [
                                [np.nanmin(x), np.nanmin(y), np.nanmin(z)],
                                [np.nanmax(x), np.nanmax(y), np.nanmax(z)],
                            ]
                        )

            axis_points = np.asarray(points)
            if extents:
                axis_points = np.vstack([axis_points, np.asarray(extents)])
            format_3d(ax, axis_points, normalized)
            ax.set_title(f"{MODEL[stage]} — {cohort}", pad=12)
            ax.legend(
                handles=handles,
                title="Instrument and severity bin",
                fontsize=6.5,
                title_fontsize=7.1,
                loc="center left",
                bbox_to_anchor=(0.98, 0.5),
            )
            fig.subplots_adjust(left=0.03, right=0.73, bottom=0.16, top=0.90)
            path = PANELS / f"{filename}_{MODEL[stage]}_{cohort}.png"
            save_panel(fig, path)
            paths.append(path)

    stitch(paths, 2, 3, SUPP / f"{filename}.png", title)


def primary_2d(first_pc: int, second_pc: int, suffix: str):
    paths = []
    for stage in STAGES:
        for cohort in COHORTS:
            data = primary_boot[
                (primary_boot["stage"] == stage)
                & (primary_boot["cohort"] == cohort)
            ]
            fig = plt.figure(figsize=(6.5, 5.2))
            ax = fig.add_subplot(111)
            ax.axhline(0, linewidth=0.8)
            ax.axvline(0, linewidth=0.8)
            points = []

            for _, row in data.iterrows():
                raw = np.array(
                    [row["delta_PC1"], row["delta_PC2"], row["delta_PC3"]],
                    float,
                )
                line = ax.plot(
                    [0, raw[first_pc]],
                    [0, raw[second_pc]],
                    marker="o",
                    linewidth=2,
                    label=row["instrument_label"],
                )[0]
                points.append([raw[first_pc], raw[second_pc]])
                covariance = covariance_from_row(row)
                subcovariance = covariance[
                    np.ix_([first_pc, second_pc], [first_pc, second_pc])
                ]
                width, height, angle = ellipse_parameters(subcovariance)
                ax.add_patch(
                    Ellipse(
                        (raw[first_pc], raw[second_pc]),
                        width=width,
                        height=height,
                        angle=angle,
                        fill=False,
                        linewidth=1.1,
                        edgecolor=line.get_color(),
                    )
                )

            limits = adaptive_limits(np.asarray(points))
            ax.set_xlim(*limits[0])
            ax.set_ylim(*limits[1])
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel(axis_label(first_pc + 1, False))
            ax.set_ylabel(axis_label(second_pc + 1, False))
            ax.set_title(f"{MODEL[stage]} — {cohort}")
            ax.legend(title="Instrument", fontsize=8, title_fontsize=8)
            fig.subplots_adjust(left=0.20, right=0.96, bottom=0.20, top=0.90)
            path = PANELS / f"primary_2D_{suffix}_{MODEL[stage]}_{cohort}.png"
            save_panel(fig, path)
            paths.append(path)

    stitch(
        paths,
        2,
        3,
        SUPP / f"FigureS7_primary_2D_bootstrap_{suffix}.png",
        f"Primary clinical directions — {suffix.replace('_', '–')} projection",
    )


def primary_heatmap():
    paths = []
    for stage in STAGES:
        data = primary_directions[
            primary_directions["stage"] == stage
        ].copy()
        vectors = []
        labels = []
        for _, row in data.iterrows():
            vector = np.asarray(
                json.loads(row["tested_pc_direction_norm_z_json"]),
                float,
            )
            vector /= np.linalg.norm(vector)
            vectors.append(vector)
            labels.append(
                f"{row['cohort']} {row['instrument_label']}  "
                f"q={q_text(row['permutation_q_across_9_contrasts'])}, "
                f"cos={row['bootstrap_direction_cosine_median']:.2f}"
            )
        matrix = np.vstack(vectors)
        maximum = np.max(np.abs(matrix))
        fig = plt.figure(figsize=(9.2, 6.0))
        ax = fig.add_subplot(111)
        image = ax.imshow(matrix, aspect="auto", vmin=-maximum, vmax=maximum)
        ax.set_xticks(range(20), [f"PC{i}" for i in range(1, 21)], rotation=90)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_title(f"{MODEL[stage]} tested 20-PC directions")
        ax.set_xlabel("Healthy-reference-standardized residual principal component")
        fig.colorbar(image, ax=ax, shrink=0.75)
        fig.tight_layout()
        path = PANELS / f"tested_heatmap_{MODEL[stage]}.png"
        save_panel(fig, path)
        paths.append(path)
    stitch(
        paths,
        1,
        2,
        MAIN / "Figure1_full20PC_clinical_direction_heatmap.png",
        "Full 20-PC clinical directions",
    )


def primary_forest():
    paths = []
    for stage in STAGES:
        data = primary_inference[
            primary_inference["stage"] == stage
        ].copy()
        data["label"] = data["cohort"] + " " + data["instrument_label"]
        data = data.sort_values(
            ["cohort", "instrument_label"],
            ascending=[False, False],
        ).reset_index(drop=True)
        fig = plt.figure(figsize=(7.4, 6.2))
        ax = fig.add_subplot(111)
        for index, row in data.iterrows():
            ax.hlines(
                index,
                row["direction_norm_bootstrap_ci_low"],
                row["direction_norm_bootstrap_ci_high"],
                linewidth=1.5,
            )
            ax.plot(row["direction_norm_in_norm_z_space"], index, marker="o")
            ax.text(
                row["direction_norm_bootstrap_ci_high"]
                + data["direction_norm_bootstrap_ci_high"].max() * 0.02,
                index,
                (
                    f"p={q_text(row['permutation_p'])}, "
                    f"q={q_text(row['permutation_q_across_9_contrasts'])}, "
                    f"cos={row['bootstrap_direction_cosine_median']:.2f}"
                ),
                va="center",
                fontsize=7,
            )
        ax.set_yticks(range(len(data)), data["label"])
        ax.set_xlabel("Observed 20-PC centroid distance")
        ax.set_title(f"{MODEL[stage]} primary inference")
        ax.set_xlim(
            0,
            data["direction_norm_bootstrap_ci_high"].max() * 1.55,
        )
        fig.tight_layout()
        path = PANELS / f"primary_forest_{MODEL[stage]}.png"
        save_panel(fig, path)
        paths.append(path)
    stitch(
        paths,
        1,
        2,
        MAIN / "Figure2_primary_bootstrap_permutation.png",
        "Primary 20-PC bootstrap and permutation results",
    )


def exact_validation_forest():
    data = exact_validation.copy()
    data["label"] = data["model"] + " — " + data["instrument_label"]
    data = data.sort_values(["model", "instrument_label"], ascending=[False, False])
    y = np.arange(len(data))
    estimate = data["validation_hedges_g"].to_numpy(float)
    low = data["g_ci_low"].to_numpy(float)
    high = data["g_ci_high"].to_numpy(float)
    fig = plt.figure(figsize=(8.5, 5.5))
    ax = fig.add_subplot(111)
    ax.errorbar(
        estimate,
        y,
        xerr=np.vstack([estimate - low, high - estimate]),
        fmt="o",
        capsize=4,
    )
    ax.axvline(0, linestyle="--")
    ax.set_yticks(y, data["label"])
    ax.set_xlabel("Hedges g in NAKO along the frozen UKB-derived direction")
    ax.set_title("Exact cross-cohort direction validation")
    for index, row in enumerate(data.itertuples()):
        ax.text(
            high[index] + 0.015,
            index,
            f"q={row.two_sided_q_BH:.3f}",
            va="center",
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(
        MAIN / "Figure3_exact_cross_cohort_validation.png",
        dpi=240,
        facecolor="white",
    )
    plt.close(fig)


def representation_summary():
    paths = []
    geometry = pca_geometry.sort_values("model")

    fig = plt.figure(figsize=(5.4, 4.3))
    ax = fig.add_subplot(111)
    ax.bar(geometry["model"], geometry["PC1_variance_percent"])
    ax.set_ylabel("Variance explained by principal component 1 (%)")
    ax.set_title("Dominant-axis variance")
    fig.tight_layout()
    path = PANELS / "representation_pc1_variance.png"
    save_panel(fig, path)
    paths.append(path)

    fig = plt.figure(figsize=(5.4, 4.3))
    ax = fig.add_subplot(111)
    ax.bar(geometry["model"], geometry["effective_rank_first20"])
    ax.set_ylabel("Effective rank of first 20 principal components")
    ax.set_title("Representation dimensionality")
    fig.tight_layout()
    path = PANELS / "representation_effective_rank.png"
    save_panel(fig, path)
    paths.append(path)

    age_plot = age_alignment.copy()
    age_plot["label"] = age_plot["model"] + " — " + age_plot["cohort"]
    age_plot["absolute_r"] = age_plot["r_PC1_model_age_prediction"].abs()
    age_plot = age_plot.sort_values("absolute_r")
    fig = plt.figure(figsize=(5.4, 4.3))
    ax = fig.add_subplot(111)
    ax.barh(age_plot["label"], age_plot["absolute_r"])
    ax.set_xlabel("|Pearson correlation|")
    ax.set_title("PC1 alignment with model age prediction")
    ax.set_xlim(0, 1.02)
    fig.tight_layout()
    path = PANELS / "representation_age_alignment.png"
    save_panel(fig, path)
    paths.append(path)

    fig = plt.figure(figsize=(5.4, 4.3))
    ax = fig.add_subplot(111)
    ax.bar(cka["cohort"], cka["linear_CKA_adjusted_20PC"])
    ax.set_ylabel("Linear centered-kernel alignment")
    ax.set_title("CNM-DNM representation similarity")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    path = PANELS / "representation_cka.png"
    save_panel(fig, path)
    paths.append(path)

    stitch(
        paths,
        2,
        2,
        MAIN / "Figure4_representation_geometry_and_similarity.png",
        "Representation geometry and cross-model similarity",
    )


def severity_forest():
    paths = []
    for stage in STAGES:
        data = severity[severity["stage"] == stage].copy()
        data["label"] = (
            data["cohort"]
            + " "
            + data["instrument_label"]
            + " "
            + data["severity_bin"]
            + " (n="
            + data["n_bin"].astype(int).astype(str)
            + ")"
        )
        data = data.sort_values(
            ["cohort", "instrument_label", "severity_order"],
            ascending=[False, True, False],
        ).reset_index(drop=True)

        fig = plt.figure(figsize=(9.0, 12.0))
        ax = fig.add_subplot(111)
        for index, row in data.iterrows():
            ax.hlines(index, row["norm_ci_low"], row["norm_ci_high"], linewidth=1.2)
            ax.plot(row["direction_norm_20D"], index, marker="o")
            ax.text(
                row["norm_ci_high"] + data["norm_ci_high"].max() * 0.012,
                index,
                (
                    f"p={q_text(row['permutation_p'])}, "
                    f"q-inst={q_text(row['permutation_q_within_instrument'])}, "
                    f"q-model={q_text(row['permutation_q_across_all_28_bins_per_model'])}"
                ),
                va="center",
                fontsize=6.5,
            )
        ax.set_yticks(range(len(data)), data["label"], fontsize=7)
        ax.set_xlabel("Observed 20-PC centroid distance")
        ax.set_title(f"{MODEL[stage]} all-instrument severity inference")
        ax.set_xlim(0, data["norm_ci_high"].max() * 1.65)
        fig.tight_layout()
        path = PANELS / f"severity_forest_{MODEL[stage]}.png"
        save_panel(fig, path)
        paths.append(path)

    stitch(
        paths,
        1,
        2,
        SUPP / "FigureS9_all_severity_bootstrap_permutation.png",
        "All-instrument severity bootstrap and permutation results",
    )


def severity_heatmap():
    paths = []
    for stage in STAGES:
        data = severity_coefficients[
            severity_coefficients["stage"] == stage
        ].copy()
        row_order = (
            data[
                [
                    "cohort",
                    "instrument_label",
                    "severity_bin",
                    "permutation_q_within_instrument",
                ]
            ]
            .drop_duplicates()
            .reset_index(drop=True)
        )
        vectors = []
        labels = []
        for row in row_order.itertuples():
            block = data[
                (data["cohort"] == row.cohort)
                & (data["instrument_label"] == row.instrument_label)
                & (data["severity_bin"] == row.severity_bin)
            ].sort_values("pc")
            vectors.append(block["unit_direction_coefficient"].to_numpy(float))
            labels.append(
                f"{row.cohort} {row.instrument_label} {row.severity_bin} "
                f"(q={q_text(row.permutation_q_within_instrument)})"
            )
        matrix = np.vstack(vectors)
        maximum = np.max(np.abs(matrix))
        fig = plt.figure(figsize=(9.5, 13.0))
        ax = fig.add_subplot(111)
        image = ax.imshow(matrix, aspect="auto", vmin=-maximum, vmax=maximum)
        ax.set_xticks(range(20), [f"PC{i}" for i in range(1, 21)], rotation=90)
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
        ax.set_title(f"{MODEL[stage]} severity directions")
        ax.set_xlabel("Healthy-reference-standardized residual principal component")
        fig.colorbar(image, ax=ax, shrink=0.55)
        fig.tight_layout()
        path = PANELS / f"severity_heatmap_{MODEL[stage]}.png"
        save_panel(fig, path)
        paths.append(path)

    stitch(
        paths,
        1,
        2,
        SUPP / "FigureS10_all_severity_full20PC_heatmap.png",
        "Full 20-PC patterns for all severity-bin comparisons",
    )


def direction_similarity_figure():
    paths = []
    for stage in STAGES:
        block = direction_similarity[
            direction_similarity["stage"] == stage
        ].copy()
        labels = list(dict.fromkeys(block["direction_1"].tolist()))
        matrix = np.empty((len(labels), len(labels)), float)
        for first_index, first in enumerate(labels):
            for second_index, second in enumerate(labels):
                value = block[
                    (block["direction_1"] == first)
                    & (block["direction_2"] == second)
                ]["cosine_similarity_tested_z_space"].iloc[0]
                matrix[first_index, second_index] = value

        fig = plt.figure(figsize=(7.3, 6.6))
        ax = fig.add_subplot(111)
        image = ax.imshow(matrix, aspect="equal", vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)), labels, rotation=90)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_title(f"{MODEL[stage]} clinical-direction similarity")
        for first_index in range(len(labels)):
            for second_index in range(len(labels)):
                ax.text(
                    second_index,
                    first_index,
                    f"{matrix[first_index, second_index]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6,
                )
        fig.colorbar(image, ax=ax, shrink=0.75)
        fig.tight_layout()
        path = PANELS / f"direction_similarity_{MODEL[stage]}.png"
        save_panel(fig, path)
        paths.append(path)

    stitch(
        paths,
        1,
        2,
        SUPP / "FigureS8_full_direction_cosine_similarity.png",
        "Similarity of complete primary clinical directions",
    )


def main() -> None:
    primary_3d(False, False, "FigureS1_primary_3D_observed_magnitude", "Primary clinical directions — observed magnitude")
    primary_3d(True, False, "FigureS2_primary_3D_normalized_direction", "Primary clinical directions — normalized orientation")
    primary_3d(False, True, "FigureS3_primary_3D_bootstrap", "Primary clinical directions with 95% bootstrap uncertainty")

    severity_3d(False, False, "FigureS4_severity_3D_observed_magnitude", "All-instrument severity directions — observed magnitude")
    severity_3d(True, False, "FigureS5_severity_3D_normalized_direction", "All-instrument severity directions — normalized orientation")
    severity_3d(False, True, "FigureS6_severity_3D_bootstrap", "All-instrument severity directions with 95% bootstrap uncertainty")

    primary_2d(0, 1, "PC1_PC2")
    primary_2d(0, 2, "PC1_PC3")
    primary_2d(1, 2, "PC2_PC3")

    primary_heatmap()
    primary_forest()
    exact_validation_forest()
    representation_summary()
    direction_similarity_figure()
    severity_forest()
    severity_heatmap()

    print("Final paper figures regenerated.")


if __name__ == "__main__":
    main()
