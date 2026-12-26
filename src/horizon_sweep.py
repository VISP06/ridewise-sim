"""30/45/60-minute lookahead horizon sweep on the shared simulator."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

from src.constants import DATA_DIR, INTERVAL_MINUTES, METRIC_COLUMNS
from src.simulation import run_simulation
from src.validation import validate_inputs

HORIZON_SWEEP_PATH = DATA_DIR / "horizon_sweep.csv"
HORIZON_SLOTS = (2, 3, 4)
HORIZON_COLUMNS = [
    "lookahead_slots",
    "horizon_minutes",
    *METRIC_COLUMNS,
    "reactive_unserved_requests",
    "saved_rides_vs_reactive",
    "cost_per_saved_ride_inr",
    "cost_per_saved_ride",
]


def run_horizon_sweep(
    data_dir: str | Path = DATA_DIR,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Run lookahead slots 2/3/4 against reactive baseline and save CSV.

    Each lookahead run lets the shared simulator plan proactive moves against
    the per-zone peak forecast over the current and next lookahead slots while
    serving current demand. Repositioning cost and dead mileage come once from
    that simulation result. ``cost_per_saved_ride(_inr)`` is incremental
    repositioning cost divided by unserved rides saved versus reactive (NaN when
    no rides are saved).
    """
    root = Path(data_dir)
    demand = pd.read_csv(root / "mock_demand.csv", parse_dates=["timestamp"])
    drivers = pd.read_csv(root / "drivers.csv")
    distances = pd.read_csv(root / "zone_distances.csv", index_col="zone_id")
    demand, drivers, distances = validate_inputs(demand, drivers, distances)
    reactive = run_simulation(
        demand, drivers, distances, proactive=False
    ).metrics
    reactive_unserved = float(reactive["unserved_requests"])
    reactive_cost = float(reactive["repositioning_cost_inr"])

    rows: list[dict[str, object]] = []
    for slots in HORIZON_SLOTS:
        result = run_simulation(
            demand,
            drivers,
            distances,
            proactive=True,
            lookahead_slots=slots,
        ).metrics
        saved = reactive_unserved - float(result["unserved_requests"])
        incremental_cost = float(result["repositioning_cost_inr"]) - reactive_cost
        unit_cost = incremental_cost / saved if saved > 0 else float("nan")
        rows.append(
            {
                "lookahead_slots": slots,
                "horizon_minutes": slots * INTERVAL_MINUTES,
                **result,
                "reactive_unserved_requests": reactive["unserved_requests"],
                "saved_rides_vs_reactive": int(saved) if saved.is_integer() else saved,
                "cost_per_saved_ride_inr": round(unit_cost, 2),
                "cost_per_saved_ride": round(unit_cost, 2),
            }
        )
    results = pd.DataFrame(rows, columns=HORIZON_COLUMNS)
    target = Path(output_path) if output_path is not None else root / "horizon_sweep.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(target, index=False)
    return results


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for the lookahead horizon sweep."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-path", type=Path, default=None)
    args = parser.parse_args(argv)
    results = run_horizon_sweep(args.data_dir, args.output_path)
    target = (
        args.output_path
        if args.output_path is not None
        else Path(args.data_dir) / "horizon_sweep.csv"
    )
    print("Lookahead horizon sweep:")
    print(results.to_string(index=False))
    print(f"\nSaved {len(results)} rows to {target}")


if __name__ == "__main__":
    main()
