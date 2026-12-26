"""Generate headless Matplotlib charts for RideWise simulation outputs."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=False)
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from src.constants import DATA_DIR, DEFAULT_ZONE_IDS, REPO_ROOT
from src.scenarios import SCENARIO_NAMES
from src.validation import zone_sort_key

DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "charts"

CHART_FILENAMES = (
    "gap_heatmap.png",
    "reactive_vs_proactive.png",
    "scenario_comparison.png",
    "horizon_sweep.png",
)

SCENARIO_LABELS = {
    "normal_day": "Normal Day",
    "monsoon_spike": "Monsoon Spike",
    "low_compliance": "Low Compliance",
    "ev_only_fleet": "EV-Only Fleet",
}

STRATEGY_COLORS = {
    "Reactive": "#64748b",
    "Proactive": "#0f766e",
}
FALLBACK_STRATEGY_COLOR = "#3b82f6"
COST_COLOR = "#d97706"
TEXT_DARK = "#1f2937"
GRID_COLOR = "#cbd5e1"


def _read_required_csv(
    path: Path,
    required_columns: tuple[str, ...],
) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"missing required input CSV: {path}")
    frame = pd.read_csv(path)
    missing = [col for col in required_columns if col not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    if frame.empty:
        raise ValueError(f"{path} must contain at least one row")
    return frame


def _numeric_series(frame: pd.DataFrame, column: str, source: Path) -> pd.Series:
    values = pd.to_numeric(frame[column], errors="coerce")
    if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError(f"{source} column {column!r} must contain finite numbers")
    return values.astype(float)


def _format_scenario(name: object) -> str:
    key = str(name)
    return SCENARIO_LABELS.get(key, key.replace("_", " ").title())


def _ordered_zones(zones: list[object]) -> list[object]:
    canonical = [zone for zone in DEFAULT_ZONE_IDS if zone in zones]
    extras = sorted(
        (zone for zone in zones if zone not in DEFAULT_ZONE_IDS),
        key=zone_sort_key,
    )
    return [*canonical, *extras]


def _new_figure(figsize: tuple[float, float]) -> Figure:
    fig = Figure(figsize=figsize)
    FigureCanvasAgg(fig)
    return fig


def _save_figure(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    return path


def _plot_gap_heatmap(data_dir: Path, output_path: Path) -> Path:
    source = data_dir / "supply_demand_gaps.csv"
    gaps = _read_required_csv(
        source,
        ("timestamp", "zone_id", "gap"),
    ).copy()
    gaps["timestamp"] = pd.to_datetime(gaps["timestamp"], errors="coerce")
    if gaps["timestamp"].isna().any():
        raise ValueError(f"{source} column 'timestamp' must contain valid datetimes")
    if gaps["zone_id"].isna().any():
        raise ValueError(f"{source} column 'zone_id' must not contain null values")
    gaps["gap"] = _numeric_series(gaps, "gap", source)
    gaps["hour"] = gaps["timestamp"].dt.hour

    matrix = gaps.pivot_table(
        index="zone_id",
        columns="hour",
        values="gap",
        aggfunc="mean",
    )
    zone_order = _ordered_zones(list(matrix.index))
    matrix = matrix.reindex(index=zone_order, columns=list(range(24)))
    values = matrix.to_numpy(dtype=float)

    finite = values[np.isfinite(values)]
    if finite.size == 0:
        vmin, vmax = -1.0, 1.0
    else:
        vmin = min(float(np.min(finite)), -1.0)
        vmax = max(float(np.max(finite)), 1.0)
    norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)

    fig = _new_figure((14, 5.4))
    ax = fig.add_subplot(1, 1, 1)
    im = ax.imshow(values, cmap="RdYlGn", norm=norm, aspect="auto")

    for row_idx in range(values.shape[0]):
        for col_idx in range(values.shape[1]):
            val = values[row_idx, col_idx]
            if not np.isfinite(val):
                continue
            label = (
                f"{val:.0f}"
                if abs(val - round(val)) < 1e-9 or abs(val) >= 10.0
                else f"{val:.1f}"
            )
            scale = vmax if val >= 0 else abs(vmin)
            color = "white" if scale > 0 and abs(val) / scale > 0.7 else TEXT_DARK
            ax.text(
                col_idx,
                row_idx,
                label,
                ha="center",
                va="center",
                fontsize=7.2,
                color=color,
            )

    ax.set_xticks(list(range(24)))
    ax.set_xticklabels([f"{h:02d}" for h in range(24)], fontsize=8.5)
    ax.set_yticks(list(range(len(zone_order))))
    ax.set_yticklabels([str(z) for z in zone_order], fontsize=9.5)
    ax.set_xticks(np.arange(-0.5, 24, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(zone_order), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)

    ax.set_xlabel("Hour of Day (24h)", fontsize=10, color=TEXT_DARK)
    ax.set_ylabel("Zone", fontsize=10, color=TEXT_DARK)
    ax.set_title(
        "Hourly Supply-Demand Gap Heatmap (Mean Idle Supply - Demand)",
        fontsize=12.5,
        fontweight="bold",
        color=TEXT_DARK,
        pad=12,
    )
    cbar = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.92)
    cbar.set_label(
        "Mean Gap (drivers / 15-min slot; < 0 shortage, > 0 surplus)",
        fontsize=9,
        color=TEXT_DARK,
    )
    fig.tight_layout()
    return _save_figure(fig, output_path)


def _plot_reactive_vs_proactive(data_dir: Path, output_path: Path) -> Path:
    source = data_dir / "metrics_comparison.csv"
    metrics = _read_required_csv(
        source,
        (
            "strategy",
            "request_fill_rate_pct",
            "driver_utilisation_pct",
            "avg_wait_min",
            "unserved_requests",
            "dead_mileage_km",
        ),
    ).copy()

    metrics["strategy"] = metrics["strategy"].astype(str)
    order = {"Reactive": 0, "Proactive": 1}
    metrics["_order"] = metrics["strategy"].map(lambda s: order.get(s, 2))
    metrics = metrics.sort_values(["_order", "strategy"], kind="mergesort").reset_index(
        drop=True
    )

    strategies = list(metrics["strategy"])
    colors = [STRATEGY_COLORS.get(s, FALLBACK_STRATEGY_COLOR) for s in strategies]
    panels = (
        ("request_fill_rate_pct", "Fill Rate", "%", "{:.2f}%", (0.0, 112.0)),
        ("driver_utilisation_pct", "Utilisation", "%", "{:.2f}%", None),
        ("avg_wait_min", "Avg Wait Time", "minutes", "{:.2f}", None),
        ("unserved_requests", "Unserved Requests", "requests", "{:.0f}", None),
        ("dead_mileage_km", "Dead Mileage", "km", "{:.1f}", None),
    )

    fig = _new_figure((15.5, 4.7))
    x_pos = np.arange(len(strategies))
    for idx, (col, title, ylabel, fmt, fixed_ylim) in enumerate(panels, start=1):
        vals = _numeric_series(metrics, col, source).to_numpy(dtype=float)
        ax = fig.add_subplot(1, 5, idx)
        bars = ax.bar(x_pos, vals, color=colors, width=0.58, edgecolor="white")
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=TEXT_DARK, pad=8)
        ax.set_ylabel(ylabel, fontsize=9, color=TEXT_DARK)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(strategies, fontsize=9)
        ax.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.7, alpha=0.8)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if fixed_ylim is not None:
            y_min, y_max = fixed_ylim
        else:
            y_min = 0.0
            peak = float(np.max(vals)) if vals.size else 1.0
            y_max = peak * 1.24 if peak > 0 else 1.0
        ax.set_ylim(y_min, y_max)

        offset = (y_max - y_min) * 0.025
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + offset,
                fmt.format(val),
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=TEXT_DARK,
            )

    fig.suptitle(
        "Reactive vs Proactive Strategy Metrics (Independent Scales)",
        fontsize=13,
        fontweight="bold",
        color=TEXT_DARK,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    return _save_figure(fig, output_path)


def _plot_scenario_comparison(data_dir: Path, output_path: Path) -> Path:
    source = data_dir / "scenario_results.csv"
    df = _read_required_csv(
        source,
        ("scenario", "strategy", "unserved_requests", "repositioning_cost_inr"),
    ).copy()
    df["scenario"] = df["scenario"].astype(str)
    df["strategy"] = df["strategy"].astype(str)
    df["unserved_requests"] = _numeric_series(df, "unserved_requests", source)
    df["repositioning_cost_inr"] = _numeric_series(df, "repositioning_cost_inr", source)

    present = list(dict.fromkeys(df["scenario"]))
    scenario_order = [s for s in SCENARIO_NAMES if s in present] + [
        s for s in present if s not in SCENARIO_NAMES
    ]
    labels = [_format_scenario(s) for s in scenario_order]

    pivot_unserved = df.pivot_table(
        index="scenario",
        columns="strategy",
        values="unserved_requests",
        aggfunc="mean",
    ).reindex(index=scenario_order)
    pivot_cost = df.pivot_table(
        index="scenario",
        columns="strategy",
        values="repositioning_cost_inr",
        aggfunc="mean",
    ).reindex(index=scenario_order)

    strategies = [
        s for s in ("Reactive", "Proactive") if s in pivot_unserved.columns
    ] + [s for s in pivot_unserved.columns if s not in ("Reactive", "Proactive")]

    fig = _new_figure((13.2, 5.2))
    ax_left = fig.add_subplot(1, 2, 1)
    ax_right = fig.add_subplot(1, 2, 2)

    x_pos = np.arange(len(scenario_order))
    width = 0.72 / max(1, len(strategies))
    offsets = (np.arange(len(strategies)) - (len(strategies) - 1) / 2.0) * width

    panel_specs = (
        (ax_left, pivot_unserved, "Unserved Requests", "Unserved Requests", "{:.0f}"),
        (
            ax_right,
            pivot_cost,
            "Repositioning Cost (INR)",
            "Cost (INR)",
            "{:,.0f}",
        ),
    )
    for ax, pivot, title, ylabel, fmt in panel_specs:
        strategy_series = {
            strat: (
                pivot[strat].fillna(0.0).to_numpy(dtype=float)
                if strat in pivot.columns
                else np.zeros(len(scenario_order), dtype=float)
            )
            for strat in strategies
        }
        max_val = max(
            (float(np.max(vals)) for vals in strategy_series.values() if vals.size),
            default=0.0,
        )
        label_pad = (max_val if max_val > 0 else 1.0) * 0.02
        for strat_idx, strat in enumerate(strategies):
            vals = strategy_series[strat]
            bars = ax.bar(
                x_pos + offsets[strat_idx],
                vals,
                width=width * 0.94,
                label=strat,
                color=STRATEGY_COLORS.get(strat, FALLBACK_STRATEGY_COLOR),
                edgecolor="white",
            )
            for bar, val in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + label_pad,
                    fmt.format(val),
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    color=TEXT_DARK,
                )
        ax.set_ylim(0.0, max_val * 1.18 if max_val > 0 else 1.0)
        ax.set_title(title, fontsize=11, fontweight="bold", color=TEXT_DARK, pad=8)
        ax.set_ylabel(ylabel, fontsize=9.5, color=TEXT_DARK)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, fontsize=9)
        ax.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.7, alpha=0.8)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, legend_labels = ax_left.get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=len(strategies),
        frameon=False,
        fontsize=9.5,
    )
    fig.suptitle(
        "Scenario Comparison: Unserved Requests vs Repositioning Cost",
        fontsize=13,
        fontweight="bold",
        color=TEXT_DARK,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.87))
    return _save_figure(fig, output_path)


def _padded_limits(values: np.ndarray, pad_fraction: float = 0.22) -> tuple[float, float]:
    low = float(np.min(values))
    high = float(np.max(values))
    span = high - low
    if span <= 0:
        margin = max(abs(high) * 0.15, 1.0)
    else:
        margin = span * pad_fraction
    return low - margin, high + margin


def _plot_horizon_sweep(data_dir: Path, output_path: Path) -> Path:
    source = data_dir / "horizon_sweep.csv"
    df = _read_required_csv(
        source,
        (
            "horizon_minutes",
            "unserved_requests",
            "dead_mileage_km",
            "repositioning_cost_inr",
        ),
    ).copy()
    df["horizon_minutes"] = _numeric_series(df, "horizon_minutes", source)
    df["unserved_requests"] = _numeric_series(df, "unserved_requests", source)
    df["dead_mileage_km"] = _numeric_series(df, "dead_mileage_km", source)
    df["repositioning_cost_inr"] = _numeric_series(df, "repositioning_cost_inr", source)
    df = df.sort_values("horizon_minutes", kind="mergesort").reset_index(drop=True)

    horizons = df["horizon_minutes"].to_numpy(dtype=float)
    unserved = df["unserved_requests"].to_numpy(dtype=float)
    dead_km = df["dead_mileage_km"].to_numpy(dtype=float)
    cost = df["repositioning_cost_inr"].to_numpy(dtype=float)

    if "lookahead_slots" in df.columns:
        slots = _numeric_series(df, "lookahead_slots", source).to_numpy(dtype=float)
        x_labels = [
            f"{h:.0f} min\n({s:.0f} slots)" for h, s in zip(horizons, slots)
        ]
    else:
        x_labels = [f"{h:.0f} min" for h in horizons]

    fig = _new_figure((12.0, 4.9))
    ax_left = fig.add_subplot(1, 2, 1)
    ax_left.plot(
        horizons,
        unserved,
        color=STRATEGY_COLORS["Proactive"],
        marker="o",
        markersize=7,
        linewidth=2.2,
    )
    ax_left.set_ylim(*_padded_limits(unserved))
    for h, val in zip(horizons, unserved):
        ax_left.annotate(
            f"{val:.0f}",
            xy=(h, val),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8.8,
            color=TEXT_DARK,
        )
    ax_left.set_title(
        "Unserved Requests vs Lookahead Horizon",
        fontsize=11,
        fontweight="bold",
        color=TEXT_DARK,
        pad=8,
    )
    ax_left.set_xlabel("Lookahead Horizon", fontsize=9.5, color=TEXT_DARK)
    ax_left.set_ylabel("Unserved Requests", fontsize=9.5, color=TEXT_DARK)
    ax_left.set_xticks(horizons)
    ax_left.set_xticklabels(x_labels, fontsize=9)
    ax_left.grid(color=GRID_COLOR, linestyle="--", linewidth=0.7, alpha=0.8)
    ax_left.spines["top"].set_visible(False)
    ax_left.spines["right"].set_visible(False)

    ax_right = fig.add_subplot(1, 2, 2)
    ax_cost = ax_right.twinx()

    line_km = ax_right.plot(
        horizons,
        dead_km,
        color=STRATEGY_COLORS["Proactive"],
        marker="o",
        markersize=7,
        linewidth=2.2,
        label="Dead Mileage (km)",
    )[0]
    line_cost = ax_cost.plot(
        horizons,
        cost,
        color=COST_COLOR,
        marker="s",
        markersize=6.5,
        linewidth=2.2,
        linestyle="--",
        label="Repositioning Cost (INR)",
    )[0]

    ax_right.set_ylim(*_padded_limits(dead_km, pad_fraction=0.28))
    ax_cost.set_ylim(*_padded_limits(cost, pad_fraction=0.28))
    for h, val in zip(horizons, dead_km):
        ax_right.annotate(
            f"{val:.1f} km",
            xy=(h, val),
            xytext=(0, -14),
            textcoords="offset points",
            ha="center",
            fontsize=8.3,
            color=STRATEGY_COLORS["Proactive"],
        )
    for h, val in zip(horizons, cost):
        ax_cost.annotate(
            f"INR {val:,.0f}",
            xy=(h, val),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=8.3,
            color=COST_COLOR,
        )

    ax_right.set_title(
        "Dead Mileage & Repositioning Cost Trade-off",
        fontsize=11,
        fontweight="bold",
        color=TEXT_DARK,
        pad=8,
    )
    ax_right.set_xlabel("Lookahead Horizon", fontsize=9.5, color=TEXT_DARK)
    ax_right.set_ylabel(
        "Dead Mileage (km)", fontsize=9.5, color=STRATEGY_COLORS["Proactive"]
    )
    ax_cost.set_ylabel("Repositioning Cost (INR)", fontsize=9.5, color=COST_COLOR)
    ax_right.tick_params(axis="y", colors=STRATEGY_COLORS["Proactive"])
    ax_cost.tick_params(axis="y", colors=COST_COLOR)
    ax_right.set_xticks(horizons)
    ax_right.set_xticklabels(x_labels, fontsize=9)
    ax_right.grid(color=GRID_COLOR, linestyle="--", linewidth=0.7, alpha=0.8)
    ax_right.spines["top"].set_visible(False)
    ax_cost.spines["top"].set_visible(False)
    ax_right.legend(
        handles=[line_km, line_cost],
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor=GRID_COLOR,
        fontsize=8.5,
    )

    fig.suptitle(
        "Lookahead Horizon Sweep Trade-off (30 / 45 / 60 min)",
        fontsize=13,
        fontweight="bold",
        color=TEXT_DARK,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    return _save_figure(fig, output_path)


def plot_results(
    data_dir: str | Path = DATA_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> list[Path]:
    """Render all four RideWise summary charts as headless PNG files."""
    src_dir = Path(data_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        _plot_gap_heatmap(src_dir, out_dir / "gap_heatmap.png"),
        _plot_reactive_vs_proactive(src_dir, out_dir / "reactive_vs_proactive.png"),
        _plot_scenario_comparison(src_dir, out_dir / "scenario_comparison.png"),
        _plot_horizon_sweep(src_dir, out_dir / "horizon_sweep.png"),
    ]


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for generating RideWise evaluation charts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    paths = plot_results(args.data_dir, args.output_dir)
    print(f"Saved {len(paths)} charts to {args.output_dir}:")
    for path in paths:
        print(f"  - {path}")


if __name__ == "__main__":
    main()
