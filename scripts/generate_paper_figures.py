#!/usr/bin/env python3
"""Generate the three numeric figure sets referenced by the PRISM paper.

Inputs are the fresh CSV outputs written by run_paper_experiments.py.  The
script exports PDF, SVG, and 450-dpi PNG files to the requested output
directory without reading any historical result files.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
METHODS = ["PRISM", "RollingHorizonPRISM", "CruxLite", "ECMP", "VarysLite", "RapierLite", "TiresiasLite"]
LABELS = {
    "PRISM": "PRISM",
    "RollingHorizonPRISM": "RH-PRISM",
    "CruxLite": "Crux",
    "ECMP": "ECMP",
    "VarysLite": "Varys",
    "RapierLite": "Rapier",
    "TiresiasLite": "Tiresias",
    "PRISMNoPrediction": "PRISM w/o prediction",
}
COLORS = {
    "PRISM": "#1E88E5",
    "RollingHorizonPRISM": "#FB8C00",
    "CruxLite": "#43A047",
    "ECMP": "#777777",
    "VarysLite": "#00897B",
    "RapierLite": "#7E57C2",
    "TiresiasLite": "#D32F2F",
    "PRISMNoPrediction": "#D32F2F",
}
HATCHES = {"PRISM": "//", "RollingHorizonPRISM": "xx", "CruxLite": "\\\\", "ECMP": "..", "VarysLite": "--", "RapierLite": "++", "TiresiasLite": "//"}


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def summary(results: Path, family: str, condition: str) -> dict[str, dict[str, str]]:
    path = results / family / condition / "summary.csv"
    if not path.is_file():
        raise FileNotFoundError(f"missing result summary: {path}")
    return {row["mode"]: row for row in rows(path)}


def jobs(results: Path, family: str, condition: str) -> list[dict[str, str]]:
    path = results / family / condition / "jobs.csv"
    if not path.is_file():
        raise FileNotFoundError(f"missing job output: {path}")
    return rows(path)


def percentile(values: list[float], quantile: float) -> float:
    values = sorted(values)
    position = (len(values) - 1) * quantile
    lower, upper = math.floor(position), math.ceil(position)
    return values[lower] if lower == upper else values[lower] + (position - lower) * (values[upper] - values[lower])


def configure() -> None:
    plt.rcParams.update({
        "font.family": "Arial",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.labelsize": 9,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.75,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def style_axis(ax: plt.Axes, *, grid: bool = True) -> None:
    ax.set_facecolor("#F5F6F7")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=3, width=0.65, color="#4D4D4D")
    if grid:
        ax.grid(axis="y", color="#D9DDE1", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def export(figure: plt.Figure, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    for suffix, options in {
        "pdf": {"bbox_inches": "tight"},
        "svg": {"bbox_inches": "tight"},
        "png": {"bbox_inches": "tight", "dpi": 450},
    }.items():
        figure.savefig(destination.with_suffix(f".{suffix}"), **options)
    plt.close(figure)


def plot_main(results: Path, output: Path) -> None:
    metric_specs = [
        ("completed_weighted_goodput", "Completed WGP", 2),
        ("avg_completed_jct_sec", "Mean completed JCT (s)", 3),
        ("p95_completed_jct_sec", "P95 completed JCT (s)", 3),
    ]
    figure, axes = plt.subplots(2, 3, figsize=(9.6, 5.2), layout="constrained")
    legend_handles = []
    for row_index, scale in enumerate((40, 80)):
        data = summary(results, "main", f"{scale}jobs")
        for column, (metric, ylabel, decimals) in enumerate(metric_specs):
            ax = axes[row_index, column]
            style_axis(ax)
            values = [float(data[method][metric]) for method in METHODS]
            bars = ax.bar(
                range(len(METHODS)),
                values,
                color=[COLORS[method] for method in METHODS],
                edgecolor="#222222",
                linewidth=0.65,
                zorder=3,
            )
            for bar, method in zip(bars, METHODS):
                bar.set_hatch(HATCHES[method])
            if not legend_handles:
                legend_handles = list(bars)
            ax.set_ylim(0, max(values) * 1.23)
            ax.set_ylabel(ylabel)
            ax.set_xticks(range(len(METHODS)))
            ax.set_xticklabels([LABELS[method] for method in METHODS], rotation=42, ha="right" if row_index else "center")
            if column == 1:
                ax.set_title(f"{scale}-job workload", pad=13)
            if row_index == 0:
                ax.tick_params(labelbottom=False)
            ax.text(-0.17, 1.06, chr(ord("a") + row_index * 3 + column), transform=ax.transAxes, fontsize=10, fontweight="bold")
    figure.legend(legend_handles, [LABELS[method] for method in METHODS], ncol=7, loc="upper center", bbox_to_anchor=(0.5, 1.07), frameon=False)
    export(figure, output / "fig_main_comparison")


def plot_ecdf(results: Path, output: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(8.8, 3.3), layout="constrained")
    for axis, scale in zip(axes, (40, 80)):
        style_axis(axis, grid=False)
        for method in METHODS:
            values = sorted(
                float(row["jct_sec"])
                for row in jobs(results, "main", f"{scale}jobs")
                if row["mode"] == method and row["completed"].lower() == "true"
            )
            if not values:
                continue
            y = [(index + 1) / len(values) for index in range(len(values))]
            linestyle = "-" if method in {"PRISM", "RollingHorizonPRISM"} else "--"
            axis.step(values, y, where="post", color=COLORS[method], linestyle=linestyle, linewidth=1.25 if method == "PRISM" else 0.9, label=LABELS[method])
        axis.set_xscale("log")
        axis.set_xlim(0.004, 40)
        axis.set_ylim(0, 1.02)
        axis.set_xlabel("JCT (s, log scale)")
        axis.set_ylabel("Empirical CDF")
        axis.set_title(f"{scale}-job TCP")
        axis.legend(loc="lower right", ncol=2, frameon=False)
    export(figure, output / "fig_jct_ecdf")


def plot_prediction(results: Path, output: Path) -> None:
    scales = (20, 40, 80)
    data: dict[int, dict[str, tuple[float, float, float]]] = {}
    for scale in scales:
        summary_rows = summary(results, "prediction", f"{scale}jobs")
        grouped = {
            method: {
                row["job_id"]: float(row["jct_sec"])
                for row in jobs(results, "prediction", f"{scale}jobs")
                if row["mode"] == method and row["completed"].lower() == "true"
            }
            for method in ("PRISM", "PRISMNoPrediction")
        }
        common = set(grouped["PRISM"]) & set(grouped["PRISMNoPrediction"])
        if not common:
            raise RuntimeError(f"no common completed jobs at {scale} jobs")
        data[scale] = {}
        for method in grouped:
            jcts = [grouped[method][job_id] for job_id in common]
            data[scale][method] = (
                float(summary_rows[method]["completed_weighted_goodput"]),
                sum(jcts) / len(jcts),
                percentile(jcts, 0.95),
            )

    specs = [(0, "Completed WGP", "Higher is better"), (1, "Mean common-cohort JCT (s)", "Lower is better"), (2, "P95 common-cohort JCT (s)", "Lower is better")]
    figure, axes = plt.subplots(1, 3, figsize=(9.4, 2.85), layout="constrained")
    for index, ylabel, direction in specs:
        ax = axes[index]
        style_axis(ax)
        values = {}
        for method, marker in (("PRISM", "o"), ("PRISMNoPrediction", "s")):
            series = [data[scale][method][index] for scale in scales]
            values[method] = series
            ax.plot(scales, series, color=COLORS[method], linewidth=2, marker=marker, markersize=5.8, markeredgecolor="white", markeredgewidth=0.9, label=LABELS[method], zorder=3)
        all_values = [value for series in values.values() for value in series]
        pad = max((max(all_values) - min(all_values)) * 0.2, 10.0 if index == 0 else 0.02)
        ax.set_xlim(16, 84)
        ax.set_ylim(max(0, min(all_values) - pad), max(all_values) + pad)
        ax.set_xticks(scales)
        ax.set_xlabel("Number of jobs")
        ax.set_ylabel(ylabel)
        ax.text(-0.17, 1.05, chr(ord("a") + index), transform=ax.transAxes, fontsize=10, fontweight="bold")
        ax.text(0.98, 0.05, direction, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.2, color="#555555")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.08), frameon=False)
    figure.text(0.5, 0.0, "JCT common-cohort sizes: n = 19, 39, 78", ha="center", fontsize=7.5, color="#555555")
    export(figure, output / "fig_prediction_availability")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    configure()
    plot_main(args.results, args.out)
    plot_ecdf(args.results, args.out)
    plot_prediction(args.results, args.out)
    print(f"WROTE figures to {args.out}")


if __name__ == "__main__":
    main()
