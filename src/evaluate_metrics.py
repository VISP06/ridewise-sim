"""Compare reactive and cost-aware proactive driver allocation."""
from __future__ import annotations
from pathlib import Path
import pandas as pd

from src.constants import (
    BASE_PICKUP_WAIT_MIN,
    DATA_DIR,
    METRIC_COLUMNS,
    METRICS_PATH,
)
from src.simulation import run_simulation
from src.validation import validate_inputs

DEFAULT_DATA_DIR = DATA_DIR
DEFAULT_METRICS_PATH = METRICS_PATH


def simulate(
    demand: pd.DataFrame,
    drivers: pd.DataFrame,
    distances: pd.DataFrame | None,
    proactive: bool,
) -> dict[str, object]:
    """Run the shared rolling simulation and return its metric row."""
    demand, drivers, distances = validate_inputs(
        demand, drivers, distances, require_proactive=proactive
    )
    result = run_simulation(
        demand,
        drivers,
        distances,
        proactive=proactive,
        base_pickup_wait_min=BASE_PICKUP_WAIT_MIN,
    )
    return result.metrics


def evaluate(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    output_path: str | Path = DEFAULT_METRICS_PATH,
    *,
    demand_path: str | Path | None = None,
) -> pd.DataFrame:
    """Run both strategies on the same input day and save their metrics."""
    root = Path(data_dir)
    demand_file = Path(demand_path) if demand_path is not None else root / "mock_demand.csv"
    demand = pd.read_csv(demand_file, parse_dates=["timestamp"])
    drivers = pd.read_csv(root / "drivers.csv")
    distances = pd.read_csv(root / "zone_distances.csv", index_col="zone_id")
    results = pd.DataFrame(
        [
            simulate(demand, drivers, distances, False),
            simulate(demand, drivers, distances, True),
        ],
        columns=METRIC_COLUMNS,
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    return results
