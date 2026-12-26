"""Shared constants for the RideWise simulation and gap-analysis modules."""
from __future__ import annotations
from pathlib import Path

SEED = 42
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"

ZONES_PATH = DATA_DIR / "zones.csv"
DRIVERS_PATH = DATA_DIR / "drivers.csv"
DISTANCES_PATH = DATA_DIR / "zone_distances.csv"
DEMAND_PATH = DATA_DIR / "mock_demand.csv"
GAPS_PATH = DATA_DIR / "supply_demand_gaps.csv"
METRICS_PATH = DATA_DIR / "metrics_comparison.csv"

INTERVAL_MINUTES = 15
NEAR_INTEGER_TOLERANCE = 1e-9

WILLINGNESS_THRESHOLD = 0.5
BASE_PICKUP_WAIT_MIN = 4.0
AVG_SPEED_KMH = 20.0
UNSERVED_WAIT_PENALTY_MIN = 15.0
MAX_WAIT_CAP_MIN = 30.0

IDLE = "idle"
BUSY = "busy"
DRIVER_STATUSES = (IDLE, BUSY)
VEHICLE_TYPES = ("fuel", "ev")

DEFAULT_ZONE_IDS = (
    "Majestic",
    "MG Road",
    "Indiranagar",
    "Koramangala",
    "Whitefield",
    "Hebbal",
)
ZONE_COLUMNS = ["zone_id", "latitude", "longitude"]
DEMAND_COLUMNS = ["timestamp", "zone_id", "predicted_demand"]
DRIVER_COLUMNS = [
    "driver_id",
    "current_zone",
    "status",
    "vehicle_type",
    "cost_per_km",
    "willingness_score",
    "max_reloc_km",
]
DISTANCE_INDEX_COLUMN = "zone_id"
GAP_COLUMNS = [
    "timestamp",
    "zone_id",
    "predicted_demand",
    "available_supply",
    "gap",
    "zone_status",
    "target_quota",
]
GAP_DTYPES = {
    "timestamp": "datetime64[ns]",
    "zone_id": "object",
    "predicted_demand": "int64",
    "available_supply": "int64",
    "gap": "int64",
    "zone_status": "object",
    "target_quota": "int64",
}
METRIC_COLUMNS = [
    "strategy",
    "driver_utilisation_pct",
    "request_fill_rate_pct",
    "avg_wait_min",
    "unserved_requests",
    "dead_mileage_km",
    "repositioning_cost_inr",
    "moves",
]
