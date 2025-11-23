"""Utility script to visualize LOBO Reptile experiment results."""
import argparse
import os
from typing import Dict, Iterable, List, Sequence

import matplotlib
matplotlib.use("Agg")  # Use headless backend for batch environments
import matplotlib.pyplot as plt
from matplotlib import colors
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "dataset",
    "heldout_battery",
    "model",
    "support_frac",
    "support_mode",
    "mae",
    "rmse",
    "mape",
}
METRICS: Sequence[str] = ("mae", "mape", "rmse")

# Shared red–orange–white palette used by the baseline visualizer.
RED_ORANGE_WHITE = ["#b30000", "#ff7f0e", "#ffb347", "#ffd8a8", "#fff1e6"]
LINE_COLORS = RED_ORANGE_WHITE
LINE_STYLES = ["-", "--", "-.", ":"]
LINE_MARKERS = ["o", "s", "^", "D"]
HEATMAP_CMAP = colors.LinearSegmentedColormap.from_list(
    "white_orange_red",
    [RED_ORANGE_WHITE[-1], RED_ORANGE_WHITE[1], RED_ORANGE_WHITE[0]],
)


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def read_results(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Cannot find results CSV at: {csv_path}")
    df = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Results file missing required columns: {sorted(missing)}")
    df["model"] = df["model"].astype(str)
    df["support_frac"] = df["support_frac"].astype(float)
    df["support_mode"] = df["support_mode"].astype(str)
    return df


def summarise_metrics(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    grouped = (
        df.groupby(["dataset", "support_mode", "model", "support_frac"], dropna=False)[metric]
        .agg(["mean", "median", "std", "count"])
        .reset_index()
    )
    grouped = grouped.sort_values(
        ["dataset", "support_mode", "model", "support_frac"]
    ).reset_index(drop=True)
    return grouped


def _format_frac(frac: float) -> str:
    if float(frac).is_integer():
        return f"{int(frac)}"
    return f"{frac:.2f}".rstrip("0")


def _ordered_unique(values: Iterable[float]) -> List[float]:
    return sorted(pd.unique(list(values)))


def _sanitize(text: str) -> str:
    return text.replace("/", "-").replace(" ", "_")


def plot_combined_line_heat_figures(df: pd.DataFrame, out_dir: str) -> Dict[str, Dict[str, str]]:
    outputs: Dict[str, Dict[str, str]] = {}
    datasets = sorted(df["dataset"].unique())
    modes = sorted(df["support_mode"].unique())
    if not datasets:
        raise ValueError("No datasets present in the results file.")

    models = sorted(df["model"].unique())
    palette = {m: LINE_COLORS[idx % len(LINE_COLORS)] for idx, m in enumerate(models)}

    for mode in modes:
        mode_mask = df["support_mode"] == mode
        mode_df = df[mode_mask]
        if mode_df.empty:
            continue

        # ---------- Line chart figure ----------
        line_fig, line_axes = plt.subplots(
            len(METRICS),
            len(datasets),
            figsize=(5.4 * len(datasets), 2.6 * len(METRICS)),
            squeeze=False,
            sharex=False,
        )
        legend_handles: List = []
        legend_labels: List[str] = []

        mode_fracs = _ordered_unique(mode_df["support_frac"].tolist())
        if not mode_fracs:
            plt.close(line_fig)
            continue

        for row, metric in enumerate(METRICS):
            for col, dataset in enumerate(datasets):
                ax = line_axes[row, col]
                subset = mode_df[mode_df["dataset"] == dataset]
                if subset.empty:
                    ax.set_axis_off()
                    continue

                models_in_subset = sorted(subset["model"].unique())
                for m_idx, model in enumerate(models_in_subset):
                    rows = (
                        subset[subset["model"] == model]
                        .groupby("support_frac", dropna=False)[metric]
                        .mean()
                    )
                    xs = []
                    ys = []
                    for frac in mode_fracs:
                        xs.append(frac)
                        ys.append(rows.get(frac, np.nan))
                    color = palette.get(model, LINE_COLORS[m_idx % len(LINE_COLORS)])
                    style = LINE_STYLES[m_idx % len(LINE_STYLES)]
                    marker = LINE_MARKERS[m_idx % len(LINE_MARKERS)]
                    line, = ax.plot(
                        xs,
                        ys,
                        marker=marker,
                        linestyle=style,
                        label=model,
                        color=color,
                        linewidth=1.8,
                    )
                    for x, y in zip(xs, ys):
                        if np.isnan(y):
                            continue
                        ax.annotate(
                            f"{y:.3f}",
                            xy=(x, y),
                            xytext=(0, 6),
                            textcoords="offset points",
                            fontsize=7,
                        )
                    if model not in legend_labels:
                        legend_labels.append(model)
                        legend_handles.append(line)

                ax.set_xticks(mode_fracs)
                ax.set_xticklabels([_format_frac(frac) for frac in mode_fracs])
                if row == len(METRICS) - 1:
                    ax.set_xlabel("Support fraction")
                if col == 0:
                    ax.set_ylabel(metric.upper())
                ax.set_title(dataset)
                ax.grid(True, linestyle="--", alpha=0.35)

        if legend_handles:
            line_fig.legend(
                legend_handles,
                legend_labels,
                loc="lower center",
                ncol=min(len(legend_labels), 3),
                frameon=False,
                bbox_to_anchor=(0.5, -0.02),
            )

        line_fig.suptitle(f"Reptile line charts – mode: {mode}")
        line_fig.tight_layout(rect=[0, 0.05, 1, 0.97])
        mode_tag = _sanitize(mode)
        line_path = os.path.join(out_dir, f"reptile_line_{mode_tag}.png")
        line_fig.savefig(line_path, dpi=220)
        plt.close(line_fig)

        # ---------- Heatmap figure ----------
        heat_fig, heat_axes = plt.subplots(
            len(METRICS),
            len(datasets),
            figsize=(5.4 * len(datasets), 2.6 * len(METRICS)),
            squeeze=False,
        )
        for row, metric in enumerate(METRICS):
            finite_values: List[float] = []
            for dataset in datasets:
                subset = mode_df[mode_df["dataset"] == dataset]
                if subset.empty:
                    continue
                pivot = (
                    subset.groupby(["model", "support_frac"], dropna=False)[metric]
                    .mean()
                    .unstack()
                    .sort_index()
                )
                if pivot.empty:
                    continue
                vals = pivot.values.astype(float)
                finite_values.extend(vals[np.isfinite(vals)].tolist())
            if finite_values:
                vmin = float(min(finite_values))
                vmax = float(max(finite_values))
                if vmin == vmax:
                    vmax = vmin + 1e-6
            else:
                vmin, vmax = 0.0, 1.0

            row_axes = []
            row_im = None
            for col, dataset in enumerate(datasets):
                ax = heat_axes[row, col]
                subset = mode_df[mode_df["dataset"] == dataset]
                if subset.empty:
                    ax.set_axis_off()
                    continue
                pivot = (
                    subset.groupby(["model", "support_frac"], dropna=False)[metric]
                    .mean()
                    .unstack()
                    .sort_index()
                )
                if pivot.empty:
                    ax.set_axis_off()
                    continue
                fracs = pivot.columns.tolist()
                models_heat = pivot.index.tolist()
                im = ax.imshow(
                    pivot.values,
                    aspect="auto",
                    cmap=HEATMAP_CMAP,
                    vmin=vmin,
                    vmax=vmax,
                )
                row_im = im
                row_axes.append(ax)
                if col == 0:
                    ax.set_ylabel(metric.upper())
                ax.set_xticks(np.arange(len(fracs)))
                ax.set_xticklabels([_format_frac(frac) for frac in fracs])
                ax.set_yticks(np.arange(len(models_heat)))
                ax.set_yticklabels(models_heat)
                ax.set_xlabel("Support fraction")
                ax.set_title(dataset)
                with np.errstate(invalid="ignore"):
                    values = pivot.values.astype(float)
                    if np.isfinite(values).any():
                        threshold = float(np.nanmean(values))
                    else:
                        threshold = 0.0
                for i, model in enumerate(models_heat):
                    for j, frac in enumerate(fracs):
                        value = pivot.iloc[i, j]
                        if np.isnan(value):
                            label = "–"
                            color = "white"
                        else:
                            label = f"{value:.4f}"
                            color = "white" if value >= threshold else "black"
                        ax.text(j, i, label, ha="center", va="center", color=color, fontsize=8)
            if row_axes and row_im is not None:
                heat_fig.colorbar(
                    row_im,
                    ax=row_axes,
                    orientation="vertical",
                    fraction=0.015,
                    pad=0.02,
                    label=metric.upper(),
                )

        heat_fig.suptitle(f"Reptile heatmaps – mode: {mode}")
        heat_fig.tight_layout(rect=[0, 0.05, 0.95, 0.97])
        heat_path = os.path.join(out_dir, f"reptile_heat_{mode_tag}.png")
        heat_fig.savefig(heat_path, dpi=220)
        plt.close(heat_fig)

        outputs[mode] = {"line": line_path, "heat": heat_path}

    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize LOBO Reptile experiment metrics.")
    parser.add_argument(
        "--input_csv",
        type=str,
        default="lobo_reptile_results_v6.csv",
        help="Path to the Reptile results CSV produced by lobo_reptile_v6_anil_pretrain.py",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="reptile_viz",
        help="Directory to store generated figures and summary tables",
    )
    args = parser.parse_args()

    df = read_results(args.input_csv)
    ensure_dir(args.output_dir)

    summary_paths: Dict[str, str] = {}

    for metric in METRICS:
        summary = summarise_metrics(df, metric)
        summary_path = os.path.join(args.output_dir, f"summary_{metric}.csv")
        summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
        summary_paths[metric] = summary_path

    combined_paths = plot_combined_line_heat_figures(df, args.output_dir)

    for metric, path in summary_paths.items():
        print(f"Saved summary table for {metric.upper()} to: {path}")
    for mode, paths in combined_paths.items():
        print(f"Saved line figure for mode {mode} to: {paths['line']}")
        print(f"Saved heatmap figure for mode {mode} to: {paths['heat']}")


if __name__ == "__main__":
    main()
