#!/usr/bin/env python3
"""
Merged two-dimensional (PC1-PC2) direction figures for the primary, severity and diagnosis analyses.

Inputs (in $CNM_DIRECTIONAL_DIR/tables):
- Table_primary_arrow_bootstrap_visual.csv
- Table_all_instrument_severity_bootstrap_permutation.csv
- Table_diagnosis_2D_bootstrap_summary.csv
"""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.ticker import MaxNLocator
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(os.environ.get("CNM_DIRECTIONAL_DIR", "<CNM_DIRECTIONAL_DIR>"))
TABLES = ROOT / "tables"
SUPP = ROOT / "figures" / "supplementary"
PANELS = ROOT / "panels"

MODEL = {"A_latent": "CNM", "B_latent": "DNM"}
STAGES = ["A_latent", "B_latent"]
COHORTS = ["UKB", "NAKO", "FOR2107"]

PRIMARY = pd.read_csv(TABLES / "Table_primary_arrow_bootstrap_visual.csv")
SEVERITY = pd.read_csv(
    TABLES / "Table_all_instrument_severity_bootstrap_permutation.csv"
)
DIAGNOSIS = pd.read_csv(TABLES / "Table_diagnosis_2D_bootstrap_summary.csv")


def axis_label(pc: int, normalized: bool = False) -> str:
    if normalized:
        return f"Principal component {pc} direction coefficient"
    return f"Principal component {pc} score\n(healthy-reference SD)"


def covariance_from_row(row) -> np.ndarray:
    return np.array(
        [
            [row["cov_11"], row["cov_12"], row["cov_13"]],
            [row["cov_12"], row["cov_22"], row["cov_23"]],
            [row["cov_13"], row["cov_23"], row["cov_33"]],
        ],
        float,
    )


def ellipse_parameters(covariance: np.ndarray):
    chi2_95 = 5.991464547
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.clip(eigenvalues[order], 0, None)
    eigenvectors = eigenvectors[:, order]
    angle = np.degrees(
        np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0])
    )
    width, height = 2 * np.sqrt(eigenvalues * chi2_95)
    return float(width), float(height), float(angle)


def ellipse_boundary(center, width, height, angle, n=160):
    theta = np.linspace(0, 2 * np.pi, n)
    points = np.stack(
        [0.5 * width * np.cos(theta), 0.5 * height * np.sin(theta)],
        axis=1,
    )
    radians = np.radians(angle)
    rotation = np.array(
        [
            [np.cos(radians), -np.sin(radians)],
            [np.sin(radians), np.cos(radians)],
        ]
    )
    return points @ rotation.T + np.asarray(center)


def adaptive_limits(points, padding=0.12):
    points = np.asarray(points, float)
    output = []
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
        output.append((low, high))
    return output


def format_axes(ax, first_pc, second_pc, normalized):
    ax.axhline(0, linewidth=0.8)
    ax.axvline(0, linewidth=0.8)
    ax.set_xlabel(axis_label(first_pc + 1, normalized))
    ax.set_ylabel(axis_label(second_pc + 1, normalized))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_aspect("equal", adjustable="box")


def save_panel(fig, path):
    fig.savefig(path, dpi=230, facecolor="white")
    plt.close(fig)


def stitch(paths, rows, cols, output, title):
    images = [Image.open(path).convert("RGB") for path in paths]
    width = max(image.width for image in images)
    height = max(image.height for image in images)
    title_height = 82
    canvas = Image.new(
        "RGB",
        (cols * width, rows * height + title_height),
        "white",
    )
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
        draw.text(
            (x + 16, y + 12),
            chr(65 + index),
            fill="black",
            font=panel_font,
        )
    canvas.save(output, dpi=(300, 300))


def build_primary():
    for first_pc, second_pc, pair_name in [
        (0, 1, "PC1_PC2"),
        (0, 2, "PC1_PC3"),
        (1, 2, "PC2_PC3"),
    ]:
        observed_paths = []
        normalized_paths = []
        for stage in STAGES:
            for cohort in COHORTS:
                data = PRIMARY[
                    (PRIMARY["stage"] == stage)
                    & (PRIMARY["cohort"] == cohort)
                ]
                fig = plt.figure(figsize=(7.0, 5.8))
                ax = fig.add_subplot(111)
                boundaries = []
                for _, row in data.iterrows():
                    endpoint = np.array(
                        [
                            row[f"delta_PC{first_pc + 1}"],
                            row[f"delta_PC{second_pc + 1}"],
                        ],
                        float,
                    )
                    covariance = covariance_from_row(row)
                    subcovariance = covariance[
                        np.ix_([first_pc, second_pc], [first_pc, second_pc])
                    ]
                    width, height, angle = ellipse_parameters(subcovariance)
                    boundaries.extend(
                        ellipse_boundary(
                            endpoint,
                            width,
                            height,
                            angle,
                        ).tolist()
                    )
                    line = ax.plot(
                        [0, endpoint[0]],
                        [0, endpoint[1]],
                        marker="o",
                        linewidth=2,
                        label=row["instrument_label"],
                    )[0]
                    ax.add_patch(
                        Ellipse(
                            endpoint,
                            width=width,
                            height=height,
                            angle=angle,
                            fill=False,
                            linewidth=1.2,
                            edgecolor=line.get_color(),
                        )
                    )
                limits = adaptive_limits(np.asarray(boundaries))
                ax.set_xlim(*limits[0])
                ax.set_ylim(*limits[1])
                format_axes(ax, first_pc, second_pc, False)
                ax.set_title(f"{MODEL[stage]} — {cohort}")
                ax.legend(title="Instrument", fontsize=8)
                fig.tight_layout()
                path = PANELS / (
                    f"primary_observed_{pair_name}_{MODEL[stage]}_{cohort}.png"
                )
                save_panel(fig, path)
                observed_paths.append(path)

                fig = plt.figure(figsize=(7.0, 5.8))
                ax = fig.add_subplot(111)
                points = []
                for _, row in data.iterrows():
                    raw = np.array(
                        [
                            row[f"delta_PC{first_pc + 1}"],
                            row[f"delta_PC{second_pc + 1}"],
                        ],
                        float,
                    )
                    endpoint = raw / np.linalg.norm(raw)
                    points.append(endpoint)
                    ax.plot(
                        [0, endpoint[0]],
                        [0, endpoint[1]],
                        marker="o",
                        linewidth=2,
                        label=row["instrument_label"],
                    )
                limits = adaptive_limits(np.asarray(points))
                ax.set_xlim(*limits[0])
                ax.set_ylim(*limits[1])
                format_axes(ax, first_pc, second_pc, True)
                ax.set_title(f"{MODEL[stage]} — {cohort}")
                ax.legend(title="Instrument", fontsize=8)
                fig.tight_layout()
                path = PANELS / (
                    f"primary_normalized_{pair_name}_{MODEL[stage]}_{cohort}.png"
                )
                save_panel(fig, path)
                normalized_paths.append(path)

        stitch(
            observed_paths,
            2,
            3,
            SUPP / f"FigureS12_primary_2D_observed_bootstrap_{pair_name}.png",
            f"Primary clinical directions — {pair_name.replace('_', '–')} projection",
        )
        stitch(
            normalized_paths,
            2,
            3,
            SUPP / f"FigureS13_primary_2D_normalized_{pair_name}.png",
            f"Primary clinical directions — normalized {pair_name.replace('_', '–')} orientation",
        )


def build_severity():
    marker_lookup = {
        "PHQ-9": "o",
        "GAD-7": "s",
        "AUDIT": "^",
        "AUDIT-C": "^",
        "BDI-II": "o",
        "STAI-S": "s",
    }
    for first_pc, second_pc, pair_name in [
        (0, 1, "PC1_PC2"),
        (0, 2, "PC1_PC3"),
        (1, 2, "PC2_PC3"),
    ]:
        observed_paths = []
        normalized_paths = []
        for stage in STAGES:
            for cohort in COHORTS:
                data = SEVERITY[
                    (SEVERITY["stage"] == stage)
                    & (SEVERITY["cohort"] == cohort)
                ].sort_values(["instrument_label", "severity_order"])

                fig = plt.figure(figsize=(8.6, 6.3))
                ax = fig.add_subplot(111)
                boundaries = []
                colors = {}
                for _, row in data.iterrows():
                    endpoint = np.array(
                        [
                            row[f"delta_PC{first_pc + 1}"],
                            row[f"delta_PC{second_pc + 1}"],
                        ],
                        float,
                    )
                    covariance = covariance_from_row(row)
                    subcovariance = covariance[
                        np.ix_([first_pc, second_pc], [first_pc, second_pc])
                    ]
                    width, height, angle = ellipse_parameters(subcovariance)
                    boundaries.extend(
                        ellipse_boundary(
                            endpoint,
                            width,
                            height,
                            angle,
                        ).tolist()
                    )
                    instrument = row["instrument_label"]
                    marker = marker_lookup[instrument]
                    label = f"{instrument} — {row['severity_bin']}"
                    if instrument not in colors:
                        line = ax.plot(
                            [0, endpoint[0]],
                            [0, endpoint[1]],
                            marker=marker,
                            linewidth=1.7,
                            label=label,
                        )[0]
                        colors[instrument] = line.get_color()
                    else:
                        line = ax.plot(
                            [0, endpoint[0]],
                            [0, endpoint[1]],
                            marker=marker,
                            linewidth=1.7,
                            color=colors[instrument],
                            label=label,
                        )[0]
                    ax.add_patch(
                        Ellipse(
                            endpoint,
                            width=width,
                            height=height,
                            angle=angle,
                            fill=False,
                            linewidth=0.9,
                            edgecolor=line.get_color(),
                        )
                    )
                limits = adaptive_limits(np.asarray(boundaries))
                ax.set_xlim(*limits[0])
                ax.set_ylim(*limits[1])
                format_axes(ax, first_pc, second_pc, False)
                ax.set_title(f"{MODEL[stage]} — {cohort}")
                ax.legend(
                    title="Instrument and severity bin",
                    fontsize=6.3,
                    loc="center left",
                    bbox_to_anchor=(1.0, 0.5),
                )
                fig.subplots_adjust(
                    left=0.14,
                    right=0.70,
                    bottom=0.18,
                    top=0.90,
                )
                path = PANELS / (
                    f"severity_observed_{pair_name}_{MODEL[stage]}_{cohort}.png"
                )
                save_panel(fig, path)
                observed_paths.append(path)

                fig = plt.figure(figsize=(8.6, 6.3))
                ax = fig.add_subplot(111)
                points = []
                colors = {}
                for _, row in data.iterrows():
                    raw = np.array(
                        [
                            row[f"delta_PC{first_pc + 1}"],
                            row[f"delta_PC{second_pc + 1}"],
                        ],
                        float,
                    )
                    endpoint = raw / np.linalg.norm(raw)
                    points.append(endpoint)
                    instrument = row["instrument_label"]
                    marker = marker_lookup[instrument]
                    label = f"{instrument} — {row['severity_bin']}"
                    if instrument not in colors:
                        line = ax.plot(
                            [0, endpoint[0]],
                            [0, endpoint[1]],
                            marker=marker,
                            linewidth=1.7,
                            label=label,
                        )[0]
                        colors[instrument] = line.get_color()
                    else:
                        ax.plot(
                            [0, endpoint[0]],
                            [0, endpoint[1]],
                            marker=marker,
                            linewidth=1.7,
                            color=colors[instrument],
                            label=label,
                        )
                limits = adaptive_limits(np.asarray(points))
                ax.set_xlim(*limits[0])
                ax.set_ylim(*limits[1])
                format_axes(ax, first_pc, second_pc, True)
                ax.set_title(f"{MODEL[stage]} — {cohort}")
                ax.legend(
                    title="Instrument and severity bin",
                    fontsize=6.3,
                    loc="center left",
                    bbox_to_anchor=(1.0, 0.5),
                )
                fig.subplots_adjust(
                    left=0.14,
                    right=0.70,
                    bottom=0.18,
                    top=0.90,
                )
                path = PANELS / (
                    f"severity_normalized_{pair_name}_{MODEL[stage]}_{cohort}.png"
                )
                save_panel(fig, path)
                normalized_paths.append(path)

        stitch(
            observed_paths,
            2,
            3,
            SUPP / f"FigureS14_severity_2D_observed_bootstrap_{pair_name}.png",
            f"All-instrument severity directions — {pair_name.replace('_', '–')} projection",
        )
        stitch(
            normalized_paths,
            2,
            3,
            SUPP / f"FigureS15_severity_2D_normalized_{pair_name}.png",
            f"All-instrument severity directions — normalized {pair_name.replace('_', '–')} orientation",
        )


def build_diagnosis():
    family_groups = [
        (
            ["UKB_ICD10", "UKB_self_report"],
            "FigureS16_UKB_diagnosis_2D_bootstrap_PC1_PC2.png",
            "UKB diagnosis directions — PC1–PC2 with 95% bootstrap uncertainty",
        ),
        (
            ["FOR2107_individual", "FOR2107_composite"],
            "FigureS17_FOR2107_diagnosis_2D_bootstrap_PC1_PC2.png",
            "FOR2107 diagnosis directions — PC1–PC2 with 95% bootstrap uncertainty",
        ),
    ]
    for families, filename, title in family_groups:
        paths = []
        for stage in STAGES:
            for family in families:
                data = DIAGNOSIS[
                    (DIAGNOSIS["stage"] == stage)
                    & (DIAGNOSIS["family"] == family)
                ]
                if data.empty:
                    continue
                fig = plt.figure(figsize=(8.0, 6.0))
                ax = fig.add_subplot(111)
                boundaries = []
                for _, row in data.iterrows():
                    endpoint = np.array(
                        [row["arrow_PC1"], row["arrow_PC2"]],
                        float,
                    )
                    width = row["ellipse_width_95"]
                    height = row["ellipse_height_95"]
                    angle = row["ellipse_angle_degrees"]
                    boundaries.extend(
                        ellipse_boundary(
                            endpoint,
                            width,
                            height,
                            angle,
                        ).tolist()
                    )
                    line = ax.plot(
                        [0, endpoint[0]],
                        [0, endpoint[1]],
                        marker="o",
                        linewidth=1.7,
                        label=row["diagnosis"],
                    )[0]
                    ax.add_patch(
                        Ellipse(
                            endpoint,
                            width=width,
                            height=height,
                            angle=angle,
                            fill=False,
                            linewidth=0.9,
                            edgecolor=line.get_color(),
                        )
                    )
                limits = adaptive_limits(np.asarray(boundaries))
                ax.set_xlim(*limits[0])
                ax.set_ylim(*limits[1])
                format_axes(ax, 0, 1, False)
                ax.set_title(f"{MODEL[stage]} — {family}")
                ax.legend(
                    title="Diagnosis",
                    fontsize=6.3,
                    loc="center left",
                    bbox_to_anchor=(1.0, 0.5),
                )
                fig.subplots_adjust(
                    left=0.15,
                    right=0.66,
                    bottom=0.18,
                    top=0.90,
                )
                path = PANELS / f"diagnosis_{family}_{MODEL[stage]}.png"
                save_panel(fig, path)
                paths.append(path)
        stitch(paths, 2, 2, SUPP / filename, title)


def main():
    build_primary()
    build_severity()
    build_diagnosis()
    print("Two-dimensional direction figures regenerated.")


if __name__ == "__main__":
    main()
