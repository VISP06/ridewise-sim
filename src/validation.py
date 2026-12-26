"""Shared input validation for RideWise demand, driver, and distance CSVs."""
from __future__ import annotations
import math
import numbers
import numpy as np
import pandas as pd

from src import constants


def zone_sort_key(zone: object) -> tuple[int, object]:
    """Order numeric zone labels naturally, with string labels after them."""
    if isinstance(zone, numbers.Real) and not isinstance(zone, bool):
        return (0, zone)
    return (1, str(zone))


def default_known_zones() -> set[object]:
    """Return canonical zone IDs from zones.csv, falling back to defaults."""
    path = constants.DATA_DIR / "zones.csv"
    if path.is_file():
        try:
            return set(pd.read_csv(path, usecols=["zone_id"])["zone_id"])
        except (ValueError, KeyError, pd.errors.ParserError):
            pass
    return set(constants.DEFAULT_ZONE_IDS)


def _require_columns(frame: pd.DataFrame, required: set[str], name: str) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise ValueError(f"{name} must be a pandas DataFrame")
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{name} requires columns: {sorted(missing)}")


def _numeric_values(raw: pd.Series, name: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(raw.dtype) or raw.map(
        lambda value: type(value).__name__ in {"bool", "bool_"}
    ).any():
        raise ValueError(f"{name} must be numeric, not boolean")
    return pd.to_numeric(raw, errors="coerce")


def validate_horizon_slots(horizon_slots: int | None) -> int | None:
    """Validate an optional positive integer interval horizon."""
    if horizon_slots is None:
        return None
    if (
        isinstance(horizon_slots, bool)
        or not isinstance(horizon_slots, numbers.Integral)
        or horizon_slots < 1
    ):
        raise ValueError("horizon_slots must be an integer >= 1")
    return int(horizon_slots)


def validate_demand(
    demand_df: pd.DataFrame,
    known_zones: set[object] | None = None,
) -> pd.DataFrame:
    """Return a validated copy of a forecast with ceiling-normalized demand."""
    _require_columns(demand_df, set(constants.DEMAND_COLUMNS), "demand_df")
    demand = demand_df.copy()
    demand["timestamp"] = pd.to_datetime(demand["timestamp"], errors="coerce")
    if demand["timestamp"].isna().any():
        raise ValueError("timestamp must contain valid datetimes")
    demand["timestamp"] = demand["timestamp"].astype("datetime64[ns]")
    if demand["zone_id"].isna().any():
        raise ValueError("zone_id must not be null")
    values = _numeric_values(demand["predicted_demand"], "predicted_demand")
    if (
        values.isna().any()
        or not values.map(math.isfinite).all()
        or (values < 0).any()
    ):
        raise ValueError("predicted_demand must be finite and non-negative")
    rounded = values.round()
    close = (values - rounded).abs() <= constants.NEAR_INTEGER_TOLERANCE
    snapped = values.where(~close, rounded)
    demand["predicted_demand"] = np.ceil(
        snapped - constants.NEAR_INTEGER_TOLERANCE
    ).astype("int64")
    if demand.duplicated(subset=["timestamp", "zone_id"]).any():
        raise ValueError("demand must have at most one row per (timestamp, zone_id)")
    if known_zones is not None:
        unknown = set(demand["zone_id"]) - set(known_zones)
        if unknown:
            raise ValueError(f"unknown demand zone_id values: {sorted(unknown)}")
    return demand


def validate_drivers(
    drivers_df: pd.DataFrame,
    known_zones: set[object] | None = None,
    require_proactive: bool = False,
) -> pd.DataFrame:
    """Return a validated copy of the complete canonical driver fleet."""
    del require_proactive  # complete driver schema is always required
    _require_columns(drivers_df, set(constants.DRIVER_COLUMNS), "drivers_df")
    drivers = drivers_df.copy()
    if drivers["driver_id"].isna().any() or drivers["driver_id"].duplicated().any():
        raise ValueError("driver_id values must be non-null and unique")
    if drivers["current_zone"].isna().any():
        raise ValueError("current_zone must not be null")
    if not drivers["status"].isin(constants.DRIVER_STATUSES).all():
        raise ValueError(f"status values must be in {list(constants.DRIVER_STATUSES)}")
    if not drivers["vehicle_type"].isin(constants.VEHICLE_TYPES).all():
        raise ValueError(f"vehicle_type values must be in {list(constants.VEHICLE_TYPES)}")
    if known_zones is not None:
        unknown = set(drivers["current_zone"]) - set(known_zones)
        if unknown:
            raise ValueError(f"unknown driver zone_id values: {sorted(unknown)}")
    for column, lower, upper in (
        ("cost_per_km", 0.0, None),
        ("willingness_score", 0.0, 1.0),
        ("max_reloc_km", 0.0, None),
    ):
        values = _numeric_values(drivers[column], column)
        if values.isna().any() or not values.map(math.isfinite).all():
            raise ValueError(f"{column} must be finite numeric values")
        if (values < lower).any() or (upper is not None and (values > upper).any()):
            bound = f"[{lower}, {upper}]" if upper is not None else f">= {lower}"
            raise ValueError(f"{column} must be {bound}")
        drivers[column] = values
    return drivers


def validate_distances(
    distances_df: pd.DataFrame,
    known_zones: set[object] | None = None,
) -> pd.DataFrame:
    """Validate a square numeric non-negative distance matrix."""
    if not isinstance(distances_df, pd.DataFrame):
        raise ValueError("distances must be a pandas DataFrame")
    if distances_df.index.isna().any() or distances_df.columns.isna().any():
        raise ValueError("distances zone labels must not be null")
    if distances_df.index.has_duplicates or distances_df.columns.has_duplicates:
        raise ValueError("distances zone labels must be unique")
    index = set(distances_df.index)
    columns = set(distances_df.columns)
    if index != columns:
        raise ValueError("distances index and columns must contain the same zones")
    if len(distances_df.index) != len(distances_df.columns):
        raise ValueError("distances must be a square matrix")
    if known_zones is not None:
        missing_zones = set(known_zones) - index
        if missing_zones:
            raise ValueError(f"distances missing zones: {sorted(missing_zones)}")
    if any(pd.api.types.is_bool_dtype(dtype) for dtype in distances_df.dtypes) or distances_df.map(
        lambda value: type(value).__name__ in {"bool", "bool_"}
    ).any().any():
        raise ValueError("distances must be numeric, not boolean")
    numeric = distances_df.apply(pd.to_numeric, errors="coerce")
    numeric = numeric.reindex(index=distances_df.index, columns=distances_df.index)
    values = numeric.to_numpy()
    if pd.isna(values).any() or not all(math.isfinite(float(v)) for v in values.ravel()):
        raise ValueError("distances must be finite numeric values")
    if (values < 0).any():
        raise ValueError("distances must be non-negative")
    labels = list(distances_df.index)
    for i, label in enumerate(labels):
        if not math.isclose(float(values[i, i]), 0.0, abs_tol=1e-9):
            raise ValueError(f"distances diagonal for {label!r} must be zero")
        for j in range(i + 1, len(labels)):
            if not math.isclose(
                float(values[i, j]), float(values[j, i]), rel_tol=1e-9, abs_tol=1e-9
            ):
                raise ValueError("distances matrix must be symmetric")
    return distances_df


def validate_inputs(
    demand_df: pd.DataFrame,
    drivers_df: pd.DataFrame,
    distances_df: pd.DataFrame | None = None,
    require_proactive: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """Validate all inputs against one shared zone/schema contract."""
    if distances_df is not None:
        distances = validate_distances(distances_df)
        known_zones = set(distances.index)
    else:
        distances = None
        known_zones = default_known_zones()
    demand = validate_demand(demand_df, known_zones)
    drivers = validate_drivers(drivers_df, known_zones, require_proactive)
    if distances is not None:
        needed_zones = set(demand["zone_id"]) | set(drivers["current_zone"])
        validate_distances(distances, needed_zones)
    return demand, drivers, distances
