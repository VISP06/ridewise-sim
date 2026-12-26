"""Create deterministic synthetic RideWise zones, drivers, and demand."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
ZONES = pd.DataFrame([
    ("Majestic", 12.9767, 77.5713), ("MG Road", 12.9756, 77.6066),
    ("Indiranagar", 12.9784, 77.6408), ("Koramangala", 12.9352, 77.6245),
    ("Whitefield", 12.9698, 77.7500), ("Hebbal", 13.0358, 77.5970),
], columns=["zone_id", "latitude", "longitude"])


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return great-circle distance in kilometres."""
    radius = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dlat, dlon = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlon / 2) ** 2
    return float(2 * radius * np.arcsin(np.sqrt(a)))


def generate_data(output_dir: str | Path = "data", seed: int = SEED) -> None:
    """Write deterministic project input CSVs to ``output_dir``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    ZONES.to_csv(out / "zones.csv", index=False)
    n = len(ZONES)
    distances = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = round(haversine_km(*ZONES.loc[i, ["latitude", "longitude"]], *ZONES.loc[j, ["latitude", "longitude"]]) * 1.3, 1)
            distances[i, j] = distances[j, i] = d
    pd.DataFrame(distances, index=ZONES.zone_id, columns=ZONES.zone_id).rename_axis("zone_id").to_csv(out / "zone_distances.csv")
    drivers = pd.DataFrame({
        "driver_id": [f"D{i:03d}" for i in range(1, 121)],
        "current_zone": rng.choice(ZONES.zone_id, 120),
        "status": rng.choice(["idle", "busy"], 120, p=[0.68, 0.32]),
        "vehicle_type": rng.choice(["fuel", "ev"], 120, p=[0.7, 0.3]),
        "willingness_score": rng.uniform(0.15, 1.0, 120).round(2),
        "max_reloc_km": rng.integers(5, 26, 120),
    })
    drivers["cost_per_km"] = np.where(drivers.vehicle_type.eq("ev"), rng.uniform(4.0, 7.0, 120), rng.uniform(8.0, 13.0, 120)).round(2)
    drivers = drivers[["driver_id", "current_zone", "status", "vehicle_type", "cost_per_km", "willingness_score", "max_reloc_km"]]
    drivers.to_csv(out / "drivers.csv", index=False)
    profiles = np.array([1.15, 1.05, 1.0, 1.2, 0.85, 0.8])
    rows = []
    start = pd.Timestamp("2026-01-15")
    for slot in range(96):
        hour = slot / 4
        commute = 1.0 + 1.15 * np.exp(-((hour - 8) / 1.5) ** 2) + 1.35 * np.exp(-((hour - 18) / 2.0) ** 2)
        base = np.array([10, 8, 7, 8, 5, 5]) * profiles * commute
        demand = rng.poisson(base).clip(min=0)
        for zone, value in zip(ZONES.zone_id, demand):
            rows.append((start + pd.Timedelta(minutes=15 * slot), zone, int(value)))
    pd.DataFrame(rows, columns=["timestamp", "zone_id", "predicted_demand"]).to_csv(out / "mock_demand.csv", index=False)


if __name__ == "__main__":
    generate_data()
