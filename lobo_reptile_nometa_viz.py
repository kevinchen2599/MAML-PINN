"""Utility script to visualize LOBO non-meta baseline results."""
import argparse
import math
import os
from typing import Dict, Iterable, List, Sequence

import matplotlib
matplotlib.use("Agg")  # Headless backend for server environments
import matplotlib.pyplot as plt
from matplotlib import colors
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {"dataset", "heldout_battery", "model", "support_frac", "mae", "rmse", "mape"}
METRICS: Sequence[str] = ("mae", "mape", "rmse")

LINE_COLORS = ["#b30000", "#ff7f0e", "#ffb347", "#ffd8a8", "#fff1e6"]
HEATMAP_CMAP = colors.LinearSegmentedColormap.from_list(
    "white_orange_red", ["#fff1e6", "#ff7f0e", "#b30000"]
)


def ensure_dir(path: str) -> str:
    cleaned = (path or "").strip()
    if not cleaned:
        cleaned = "."
    normalized = os.path.normpath(cleaned)
    os.makedirs(normalized, exist_ok=True)
    return normalized


def read_results(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Cannot find results CSV at: {csv_path}")
    df = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Results file missing required columns: {sorted(missing)}")
    df["model"] = df["model"].astype(str)
    if df.empty:
        raise ValueError("Results file is empty.")
    df["support_frac"] = df["support_frac"].astype(float)
    return df


def summarise_metrics(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    grouped = (
        df.groupby(["dataset", "model", "support_frac"], dropna=False)[metric]
        .agg(["mean", "median", "std", "count"])
        .reset_index()
    )
    grouped = grouped.sort_values(["dataset", "model", "support_frac"]).reset_index(drop=True)
    return grouped


def _format_frac(frac: float) -> str:
    if float(frac).is_integer():
        return f"{int(frac)}"
    return f"{frac:.2f}".rstrip("0")


def _ordered_unique(values: Iterable[float]) -> List[float]:
    return sorted(pd.unique(list(values)))


def plot_metric_lineplots(df: pd.DataFrame, metric: str, out_dir: str) -> str:
    datasets = sorted(df["dataset"].unique())
    if not datasets:
        raise ValueError("No datasets present in the results file.")

    n_cols = len(datasets)
    fig, axes = plt.subplots(1, n_cols, figsize=(5.5 * n_cols, 4.5), squeeze=False)

    all_models = sorted(df["model"].unique())
    if all_models:
        palette = {
            model: LINE_COLORS[idx % len(LINE_COLORS)]
            for idx, model in enumerate(all_models)
        }
    else:
        palette = {}

    for col_idx, (ax, dataset) in enumerate(zip(axes.flat, datasets)):
        subset = df[df["dataset"] == dataset]
        fracs = _ordered_unique(subset["support_frac"].tolist())
        models = sorted(subset["model"].unique())
        if not models or not fracs:
            ax.set_axis_off()
            continue

        for model in models:
            model_subset = subset[subset["model"] == model]
            if model_subset.empty:
                continue

            grouped = (
                model_subset.groupby("support_frac", dropna=False)[metric]
                .mean()
                .reindex(fracs)
            )
            y_values = grouped.to_numpy(dtype=float)
            color = palette.get(model, LINE_COLORS[0])
            ax.plot(
                fracs,
                y_values,
                marker="o",
                label=model,
                color=color,
                linewidth=2,
            )

            for frac, value in zip(fracs, y_values):
                if np.isnan(value):
                    continue
                ax.annotate(
                    f"{value:.3f}",
                    xy=(frac, value),
                    xytext=(0, 6),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                )

        ax.set_title(dataset)
        ax.set_xlabel("Support fraction")
        ax.set_ylabel(metric.upper())
        ax.set_xticks(fracs)
        ax.set_xticklabels([_format_frac(frac) for frac in fracs])
        ax.grid(True, linestyle="--", alpha=0.35)

        if col_idx == n_cols - 1:
            ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)

    fig.suptitle(f"{metric.upper()} vs. support fraction")
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])

    out_path = os.path.join(out_dir, f"{metric}_lineplots.png")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_metric_heatmap_grid(df: pd.DataFrame, metric: str, out_dir: str) -> str:
    datasets = sorted(df["dataset"].unique())
    if not datasets:
        raise ValueError("No datasets present in the results file.")

    pivots: List[pd.DataFrame] = []
    for dataset in datasets:
        subset = df[df["dataset"] == dataset]
        pivot = (
            subset.groupby(["model", "support_frac"], dropna=False)[metric]
            .mean()
            .unstack()
            .sort_index()
        )
        pivots.append(pivot)

    fig, axes = plt.subplots(1, len(datasets), figsize=(5.5 * len(datasets), 4.5), squeeze=False)
    cmap = HEATMAP_CMAP

    all_values = [pivot.values.astype(float) for pivot in pivots if not pivot.empty]
    if all_values:
        stacked = np.concatenate([vals.flatten()[:, None] for vals in all_values], axis=0).flatten()
        stacked = stacked[~np.isnan(stacked)]
        vmin = float(stacked.min()) if stacked.size else 0.0
        vmax = float(stacked.max()) if stacked.size else 1.0
        if math.isclose(vmin, vmax):
            vmax = vmin + 1e-6
    else:
        vmin, vmax = 0.0, 1.0

    mappable = None
    for ax, dataset, pivot in zip(axes.flat, datasets, pivots):
        if pivot.empty:
            ax.set_axis_off()
            continue

        fracs = _ordered_unique(pivot.columns.tolist())
        models = pivot.index.tolist()

        im = ax.imshow(pivot.values, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        if mappable is None:
            mappable = im

        ax.set_xticks(np.arange(len(fracs)))
        ax.set_xticklabels([_format_frac(frac) for frac in fracs])
        ax.set_yticks(np.arange(len(models)))
        ax.set_yticklabels(models)
        ax.set_xlabel("Support fraction")
        ax.set_ylabel("Model")
        ax.set_title(dataset)

        with np.errstate(invalid="ignore"):
            values = pivot.values.astype(float)
            valid_vals = values[~np.isnan(values)]
            threshold = float(valid_vals.mean()) if valid_vals.size else 0.0
        for i, _ in enumerate(models):
            for j, _ in enumerate(fracs):
                value = pivot.iloc[i, j]
                if np.isnan(value):
                    label = "–"
                    text_color = "black"
                else:
                    label = f"{value:.4f}"
                    text_color = "black" if value <= threshold else "white"
                ax.text(j, i, label, ha="center", va="center", color=text_color, fontsize=9)

    fig.suptitle(f"{metric.upper()} heatmaps")
    fig.tight_layout(rect=[0, 0.03, 0.9, 0.95])

    if mappable is not None:
        cbar_ax = fig.add_axes([0.92, 0.18, 0.015, 0.64])
        fig.colorbar(mappable, cax=cbar_ax, label=metric.upper())

    out_path = os.path.join(out_dir, f"{metric}_heatmaps.png")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize LOBO non-meta baseline metrics.")
    parser.add_argument(
        "--input_csv",
        type=str,
        default="lobo_reptile_nometa_results.csv",
        help="Path to the non-meta baseline results CSV produced by lobo_reptile_nometa_baseline.py",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="nometa_viz",
        help="Directory to store generated figures and summary tables",
    )
    args = parser.parse_args()

    df = read_results(args.input_csv)
    output_dir = ensure_dir(args.output_dir)

    summary_paths: Dict[str, str] = {}
    lineplot_paths: Dict[str, str] = {}
    heatmap_paths: Dict[str, str] = {}

    for metric in METRICS:
        summary = summarise_metrics(df, metric)
        summary_path = os.path.join(output_dir, f"summary_{metric}.csv")
        summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
        summary_paths[metric] = summary_path

        lineplot_paths[metric] = plot_metric_lineplots(df, metric, output_dir)
        heatmap_paths[metric] = plot_metric_heatmap_grid(df, metric, output_dir)

    for metric, path in summary_paths.items():
        print(f"Saved summary table for {metric.upper()} to: {path}")
    for metric, path in lineplot_paths.items():
        print(f"Saved line charts for {metric.upper()} to: {path}")
    for metric, path in heatmap_paths.items():
        print(f"Saved heatmaps for {metric.upper()} to: {path}")


if __name__ == "__main__":
    main()
