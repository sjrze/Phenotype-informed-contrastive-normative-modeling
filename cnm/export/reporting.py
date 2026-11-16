"""Age-prediction summaries, plots and saving of embeddings and predictions."""

import os
from typing import Dict, Optional, Tuple, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics import mean_absolute_error

from cnm.export.cohorts import sanitize_name
from cnm.export.config import cfg
from cnm.export.embedding import cast_emb_for_save


def summarize_age(y: np.ndarray, p: np.ndarray) -> Dict[str, Any]:
    m = np.isfinite(y) & np.isfinite(p)
    if m.sum() < 10:
        return {"n": int(len(y)), "n_valid": int(m.sum()), "MAE": None, "bias": None, "r": None}

    yy = y[m]
    pp = p[m]
    mae = float(mean_absolute_error(yy, pp))
    bias = float(np.mean(pp - yy))
    r = float(np.corrcoef(yy, pp)[0, 1]) if np.std(yy) > 1e-8 and np.std(pp) > 1e-8 else float("nan")
    return {"n": int(len(y)), "n_valid": int(m.sum()), "MAE": mae, "bias": bias, "r": r}


def summarize_bag_group(out_df: pd.DataFrame) -> Dict[str, Any]:
    bag = pd.to_numeric(out_df["BAG"], errors="coerce").to_numpy()
    m = np.isfinite(bag)
    if m.sum() < 5:
        return {"n_valid_bag": int(m.sum()), "bag_mean": None, "bag_std": None}
    return {
        "n_valid_bag": int(m.sum()),
        "bag_mean": float(np.mean(bag[m])),
        "bag_std": float(np.std(bag[m], ddof=1)) if m.sum() > 1 else 0.0,
    }


def plot_pred_vs_true(ax, y, p, title: str):
    m = np.isfinite(y) & np.isfinite(p)
    ax.scatter(y[m], p[m], s=6, alpha=0.35)
    if m.sum() > 2:
        mn = float(min(np.min(y[m]), np.min(p[m])))
        mx = float(max(np.max(y[m]), np.max(p[m])))
        ax.plot([mn, mx], [mn, mx], linestyle="--", linewidth=1)
    ax.set_xlabel("True age")
    ax.set_ylabel("Predicted age")
    ax.set_title(title)


def plot_bag_vs_age(ax, y, p, title: str):
    m = np.isfinite(y) & np.isfinite(p)
    bag = p[m] - y[m]
    ax.scatter(y[m], bag, s=6, alpha=0.35)
    ax.axhline(0.0, linestyle="--", linewidth=1)
    ax.set_xlabel("True age")
    ax.set_ylabel("BAG (pred-true)")
    ax.set_title(title)


def plot_binned_mean_bag(ax, y, p, title: str):
    m = np.isfinite(y) & np.isfinite(p)
    yy = y[m]
    pp = p[m]
    if len(yy) == 0:
        ax.set_title(title)
        return

    bag = pp - yy
    bins = (yy // cfg.AGE_BIN_WIDTH).astype(int) * cfg.AGE_BIN_WIDTH
    tmp = pd.DataFrame({"bin": bins, "bag": bag})
    g = tmp.groupby("bin")["bag"]
    x = g.mean().index.to_numpy()
    mean = g.mean().to_numpy()
    sd = g.std().fillna(0).to_numpy()

    ax.plot(x, mean, marker="o")
    ax.fill_between(x, mean - sd, mean + sd, alpha=0.2)
    ax.axhline(0.0, linestyle="--", linewidth=1)
    ax.set_xlabel(f"Age bin start ({cfg.AGE_BIN_WIDTH}y)")
    ax.set_ylabel("Mean BAG")
    ax.set_title(title)


def save_one_page(pdf: PdfPages, title: str, y, p):
    stats = summarize_age(y, p)
    fig = plt.figure(figsize=(11, 8.5))
    fig.suptitle(
        f"{title}\n"
        f"n={stats['n']} | n_valid={stats['n_valid']} | "
        f"MAE={stats['MAE'] if stats['MAE'] is not None else 'NA'} | "
        f"bias={stats['bias'] if stats['bias'] is not None else 'NA'} | "
        f"r={stats['r'] if stats['r'] is not None else 'NA'}",
        fontsize=12,
    )

    ax1 = fig.add_subplot(2, 2, 1)
    plot_pred_vs_true(ax1, y, p, "Pred vs True")

    ax2 = fig.add_subplot(2, 2, 2)
    plot_bag_vs_age(ax2, y, p, "BAG vs Age")

    ax3 = fig.add_subplot(2, 2, 3)
    plot_binned_mean_bag(ax3, y, p, "Mean BAG by age bin")

    ax4 = fig.add_subplot(2, 2, 4)
    m = np.isfinite(y) & np.isfinite(p)
    if m.sum() > 0:
        ax4.hist((p[m] - y[m]), bins=50, alpha=0.8)
    ax4.axvline(0.0, linestyle="--", linewidth=1)
    ax4.set_title("BAG distribution")
    ax4.set_xlabel("BAG")
    ax4.set_ylabel("count")

    plt.tight_layout(rect=[0, 0.03, 1, 0.92])
    pdf.savefig(fig)
    plt.close(fig)


def save_full_method_embeddings(
    dataset_name: str,
    method_name: str,
    emb: np.ndarray,
    ids: np.ndarray,
    ages: np.ndarray,
    age_pred: np.ndarray,
    bag: np.ndarray,
    df_all: pd.DataFrame,
) -> Tuple[str, Optional[str]]:
    npz_fp = os.path.join(
        cfg.OUT_DIR,
        "embeddings_full",
        f"{sanitize_name(dataset_name)}__{sanitize_name(method_name)}__ALL_embeddings.npz"
    )
    np.savez_compressed(
        npz_fp,
        embeddings=cast_emb_for_save(emb),
        ids=ids.astype(str),
        age=ages.astype(np.float32),
        age_pred=age_pred.astype(np.float32),
        bag=bag.astype(np.float32),
    )
    print("Saved:", npz_fp)

    meta_fp = None
    if cfg.SAVE_FULL_METADATA_CSV:
        meta = df_all.copy().reset_index(drop=True)
        meta["ID"] = ids.astype(str)
        meta["age"] = ages.astype(float)
        meta["age_pred"] = age_pred.astype(float)
        meta["BAG"] = bag.astype(float)
        if "file_path" in meta.columns:
            cols = [c for c in meta.columns if c != "file_path"] + ["file_path"]
            meta = meta[cols]
        meta_fp = os.path.join(
            cfg.OUT_DIR,
            "embeddings_full",
            f"{sanitize_name(dataset_name)}__{sanitize_name(method_name)}__ALL_metadata.csv"
        )
        meta.to_csv(meta_fp, index=False)
        print("Saved:", meta_fp)

    return npz_fp, meta_fp


def save_subset_embeddings(method_name: str, subset_name: str, emb_sub: np.ndarray, out_df: pd.DataFrame) -> str:
    fp = os.path.join(
        cfg.OUT_DIR,
        "embeddings_subsets",
        f"{sanitize_name(method_name)}__{sanitize_name(subset_name)}__embeddings.npz"
    )
    np.savez_compressed(
        fp,
        embeddings=cast_emb_for_save(emb_sub),
        ids=out_df["ID"].astype(str).to_numpy(),
        age=out_df["age"].astype(np.float32).to_numpy(),
        age_pred=out_df["age_pred"].astype(np.float32).to_numpy(),
        bag=out_df["BAG"].astype(np.float32).to_numpy(),
    )
    print("Saved:", fp)
    return fp
