"""Deterministic seed-42 scenario comparison using the shared simulator."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

from src.constants import DATA_DIR, METRIC_COLUMNS, SEED
from src.simulation import run_simulation
from src.validation import validate_inputs

SCENARIO_RESULTS_PATH = DATA_DIR / "scenario_results.csv"
SCENARIO_NAMES = (
    "normal_day",
    "monsoon_spike",
    "low_compliance",
    "ev_only_fleet",
)

MONSOON_MULTIPLIER = 2.5
MONSOON_ZONES = ("Koramangala", "MG Road")
MONSOON_START_MINUTE = 17 * 60
MONSOON_END_MINUTE = 18 * 60 + 45
LOW_COMPLIANCE_PENALTY = 0.35
# Midpoint of the documented synthetic EV blended range (INR 4.00-7.00/km).
EV_ONLY_COST_PER_KM = 5.5

SCENARIO_COLUMNS = ["scenario", *METRIC_COLUMNS]


def apply_scenario(
    scenario: str,
    demand: pd.DataFrame,
    drivers: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return copies of seed-42 inputs transformed for one named scenario."""
    if scenario not in SCENARIO_NAMES:
        raise ValueError(f"unknown scenario: {scenario!r}")
    demand = demand.copy()
    drivers = drivers.copy()
    if scenario == "monsoon_spike":
        timestamps = pd.to_datetime(demand["timestamp"], errors="coerce")
        minute_of_day = timestamps.dt.hour * 60 + timestamps.dt.minute
        mask = (
            demand["zone_id"].isin(MONSOON_ZONES)
            & (minute_of_day >= MONSOON_START_MINUTE)
            & (minute_of_day <= MONSOON_END_MINUTE)
        )
        demand["predicted_demand"] = pd.to_numeric(
            demand["predicted_demand"]
        ).astype(float)
        demand.loc[mask, "predicted_demand"] = (
            demand.loc[mask, "predicted_demand"] * MONSOON_MULTIPLIER
        )
    elif scenario == "low_compliance":
        drivers["willingness_score"] = (
            pd.to_numeric(drivers["willingness_score"]) - LOW_COMPLIANCE_PENALTY
        ).clip(lower=0.0)
    elif scenario == "ev_only_fleet":
        drivers["vehicle_type"] = "ev"
        drivers["cost_per_km"] = EV_ONLY_COST_PER_KM
    return demand, drivers


def run_scenario(
    scenario: str,
    demand: pd.DataFrame,
    drivers: pd.DataFrame,
    distances: pd.DataFrame | None,
) -> list[dict[str, object]]:
    """Run reactive and proactive simulations for one scenario."""
    scenario_demand, scenario_drivers = apply_scenario(scenario, demand, drivers)
    demand_val, drivers_val, distances_val = validate_inputs(
        scenario_demand, scenario_drivers, distances
    )
    rows: list[dict[str, object]] = []
    for proactive in (False, True):
        result = run_simulation(
            demand_val,
            drivers_val,
            distances_val,
            proactive=proactive,
        )
        rows.append({"scenario": scenario, **result.metrics})
    return rows


def run_scenarios(
    data_dir: str | Path = DATA_DIR,
    output_path: str | Path | None = None,
    *,
    seed: int = SEED,
) -> pd.DataFrame:
    """Run all deterministic scenarios on seed-42-day inputs and save CSV."""
    if seed != SEED:
        raise ValueError(f"only seed {SEED} is supported for deterministic runs")
    root = Path(data_dir)
    demand = pd.read_csv(root / "mock_demand.csv", parse_dates=["timestamp"])
    drivers = pd.read_csv(root / "drivers.csv")
    distances = pd.read_csv(root / "zone_distances.csv", index_col="zone_id")
    rows: list[dict[str, object]] = []
    for scenario in SCENARIO_NAMES:
        rows.extend(run_scenario(scenario, demand, drivers, distances))
    results = pd.DataFrame(rows, columns=SCENARIO_COLUMNS)
    target = Path(output_path) if output_path is not None else root / "scenario_results.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(target, index=False)
    return results


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for deterministic scenario runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-path", type=Path, default=None)
    args = parser.parse_args(argv)
    results = run_scenarios(args.data_dir, args.output_path)
    target = (
        args.output_path
        if args.output_path is not None
        else Path(args.data_dir) / "scenario_results.csv"
    )
    print("Scenario results:")
    print(results.to_string(index=False))
    print(f"\nSaved {len(results)} rows to {target}")


if __name__ == "__main__":
    main()
