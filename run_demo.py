"""Run RideWise gap analysis and metrics comparison without overwriting forecasts."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

from src.constants import DATA_DIR, SEED
from src.evaluate_metrics import evaluate
from src.gap_analysis import save_gap_analysis
from src.generate_data import generate_data

REQUIRED_INPUTS = (
    "zones.csv",
    "drivers.csv",
    "zone_distances.csv",
    "mock_demand.csv",
)


def _ensure_inputs(
    data: Path,
    regenerate: bool,
    *,
    skip_demand: bool = False,
    external_demand_path: Path | None = None,
) -> None:
    files = [
        name
        for name in REQUIRED_INPUTS
        if not (skip_demand and name == "mock_demand.csv")
    ]
    if external_demand_path is not None:
        external = Path(external_demand_path).resolve()
        files = [
            name for name in files if (Path(data) / name).resolve() != external
        ]
    if files:
        generate_data(
            data,
            seed=SEED,
            only_missing=not regenerate,
            files=files,
        )


def main(argv: list[str] | None = None) -> None:
    """Execute the synthetic demonstration from the repository root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="overwrite generated input CSVs with fresh seed-42 synthetic data",
    )
    parser.add_argument(
        "--demand-path",
        type=Path,
        default=None,
        help="read forecast demand from PATH without modifying that file",
    )
    args = parser.parse_args(argv)
    data = Path(DATA_DIR)
    external_demand = Path(args.demand_path) if args.demand_path is not None else None
    demand_path = external_demand if external_demand is not None else data / "mock_demand.csv"
    _ensure_inputs(
        data,
        args.regenerate,
        skip_demand=external_demand is not None,
        external_demand_path=external_demand,
    )
    demand = pd.read_csv(demand_path, parse_dates=["timestamp"])
    drivers = pd.read_csv(data / "drivers.csv")
    distances = pd.read_csv(data / "zone_distances.csv", index_col="zone_id")
    gaps = save_gap_analysis(
        demand, drivers, data / "supply_demand_gaps.csv", distances_df=distances
    )
    metrics = evaluate(
        data,
        data / "metrics_comparison.csv",
        demand_path=demand_path,
    )
    preview_timestamps = sorted(gaps["timestamp"].unique())[:2]
    preview = gaps[gaps["timestamp"].isin(preview_timestamps)]
    print("Supply-demand rolling analysis (first two forecast intervals):")
    print(preview.to_string(index=False))
    print(f"\nSaved {len(gaps)} gap rows to {data / 'supply_demand_gaps.csv'}")
    print("\nReactive vs Proactive:")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
