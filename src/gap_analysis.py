"""Supply-demand gap analysis for forecast CSVs."""
from __future__ import annotations
from pathlib import Path
import pandas as pd

from src.constants import GAPS_PATH
from src.simulation import run_simulation
from src.validation import validate_horizon_slots, validate_inputs

DEFAULT_GAP_OUTPUT_PATH = GAPS_PATH


def analyze_supply_demand(
    demand_df: pd.DataFrame,
    drivers_df: pd.DataFrame,
    horizon_slots: int | None = None,
    distances_df: pd.DataFrame | None = None,
    *,
    distances: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compare each forecast interval and zone against rolling idle supply.

    The plan and rolling state transitions come from ``src.simulation`` so
    ``target_quota`` matches the concrete moves used by proactive evaluation.
    """
    if isinstance(horizon_slots, pd.DataFrame) and distances_df is None:
        distances_df, horizon_slots = horizon_slots, None
    if distances is not None:
        if distances_df is not None:
            raise ValueError("pass only one distance matrix")
        distances_df = distances
    horizon_slots = validate_horizon_slots(horizon_slots)
    forecast, drivers, distances = validate_inputs(demand_df, drivers_df, distances_df)
    if horizon_slots is not None and not forecast.empty:
        slots = sorted(forecast["timestamp"].unique())[:horizon_slots]
        forecast = forecast[forecast["timestamp"].isin(slots)].reset_index(drop=True)
    result = run_simulation(
        forecast,
        drivers,
        distances,
        proactive=True,
        collect_gaps=True,
    )
    assert result.gaps is not None
    return result.gaps


def save_gap_analysis(
    demand_df: pd.DataFrame,
    drivers_df: pd.DataFrame,
    output_path: str | Path = DEFAULT_GAP_OUTPUT_PATH,
    horizon_slots: int | None = None,
    distances_df: pd.DataFrame | None = None,
    *,
    distances: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Analyze and persist the full gap-analysis CSV."""
    result = analyze_supply_demand(
        demand_df,
        drivers_df,
        horizon_slots,
        distances_df,
        distances=distances,
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result
