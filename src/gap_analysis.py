"""Supply-demand gap analysis for forecast CSVs."""
from __future__ import annotations
import math
from pathlib import Path
import pandas as pd

GAP_COLUMNS = [
    "timestamp",
    "zone_id",
    "predicted_demand",
    "available_supply",
    "gap",
    "zone_status",
    "target_quota",
]


def analyze_supply_demand(
    demand_df: pd.DataFrame,
    drivers_df: pd.DataFrame,
    horizon_slots: int | None = None,
) -> pd.DataFrame:
    """Compare each forecast interval and zone against idle driver supply.

    When ``horizon_slots`` is ``None`` (default), all intervals in
    ``demand_df`` are returned (e.g., 96 intervals x 6 zones = 576 rows).
    ``target_quota`` is the integer shortfall capped by idle drivers located
    elsewhere, avoiding requests for impossible extra supply.
    """
    required = {"timestamp", "zone_id", "predicted_demand"}
    if not required.issubset(demand_df.columns):
        raise ValueError(f"demand_df requires columns: {sorted(required)}")
    if horizon_slots is not None and horizon_slots < 1:
        raise ValueError("horizon_slots must be >= 1")
    forecast = demand_df.copy()
    forecast["timestamp"] = pd.to_datetime(forecast["timestamp"])
    if forecast.duplicated(subset=["timestamp", "zone_id"]).any():
        raise ValueError("demand_df must have at most one row per (timestamp, zone_id)")
    forecast = forecast.sort_values(["timestamp", "zone_id"]).reset_index(drop=True)
    if horizon_slots is not None and not forecast.empty:
        first = forecast["timestamp"].min()
        forecast = forecast[
            forecast["timestamp"] < first + pd.Timedelta(minutes=15 * horizon_slots)
        ].reset_index(drop=True)
    idle = drivers_df[drivers_df.status.eq("idle")].groupby("current_zone").size()
    result = forecast[["timestamp", "zone_id", "predicted_demand"]].copy()
    result["available_supply"] = result["zone_id"].map(idle).fillna(0).astype(int)
    result["gap"] = result["available_supply"] - result["predicted_demand"]
    result["zone_status"] = result["gap"].map(
        lambda x: "SHORTAGE" if x < 0 else ("SURPLUS" if x > 0 else "BALANCED")
    )
    idle_elsewhere = {
        zone: int(
            drivers_df.loc[
                (drivers_df.status == "idle") & (drivers_df.current_zone != zone)
            ].shape[0]
        )
        for zone in result["zone_id"].unique()
    }
    result["target_quota"] = [
        min(int(math.ceil(max(0.0, -gap))), idle_elsewhere[zone])
        for zone, gap in zip(result["zone_id"], result["gap"])
    ]
    return result[GAP_COLUMNS]


def save_gap_analysis(
    demand_df: pd.DataFrame,
    drivers_df: pd.DataFrame,
    output_path: str | Path = "data/supply_demand_gaps.csv",
    horizon_slots: int | None = None,
) -> pd.DataFrame:
    """Analyze and persist the full gap-analysis CSV."""
    result = analyze_supply_demand(demand_df, drivers_df, horizon_slots)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result
