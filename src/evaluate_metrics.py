"""Compare reactive and cost-aware proactive driver allocation."""
from __future__ import annotations
from pathlib import Path
import pandas as pd

BASE_PICKUP_WAIT_MIN = 4.0
AVG_SPEED_KMH = 20.0
UNSERVED_WAIT_PENALTY_MIN = 15.0
MAX_WAIT_CAP_MIN = 30.0


def simulate(demand: pd.DataFrame, drivers: pd.DataFrame, distances: pd.DataFrame, proactive: bool) -> dict[str, float | str]:
    """Run a transparent interval simulation; all outcomes derive from inputs."""
    state = drivers.copy().reset_index(drop=True)
    total_requests = served = moved = 0
    busy_driver_slots = total_driver_slots = 0
    dead_km = cost = total_wait_min = 0.0
    for _, interval in demand.groupby("timestamp", sort=True):
        state["reloc_km"] = 0.0
        needs = dict(zip(interval.zone_id, interval.predicted_demand.astype(int)))
        idle_counts = state[state.status.eq("idle")].groupby("current_zone").size().to_dict()
        if proactive:
            shortages = {z: max(0, n - idle_counts.get(z, 0)) for z, n in needs.items()}
            surpluses = {z: max(0, idle_counts.get(z, 0) - needs.get(z, 0)) for z in needs}
            candidates = state[(state.status == "idle") & (state.willingness_score >= 0.5)].sort_values(["willingness_score", "cost_per_km"], ascending=[False, True])
            for idx, driver in candidates.iterrows():
                origin = driver.current_zone
                options = [(float(distances.loc[origin, dest]), dest) for dest, quota in shortages.items() if quota > 0 and surpluses.get(origin, 0) > 0]
                options = [(d, z) for d, z in options if d <= driver.max_reloc_km]
                if options:
                    km, dest = min(options)
                    state.at[idx, "current_zone"] = dest
                    state.at[idx, "reloc_km"] = km
                    shortages[dest] -= 1
                    surpluses[origin] -= 1
                    moved += 1
                    dead_km += km
                    cost += km * float(driver.cost_per_km)
        for zone, request_count in needs.items():
            available = state[(state.current_zone == zone) & state.status.eq("idle")].sort_values("reloc_km")
            count = int(available.shape[0])
            allocation = min(count, request_count)
            unserved_zone = request_count - allocation
            served += allocation
            total_requests += request_count
            if allocation:
                chosen = available.iloc[:allocation]
                state.loc[chosen.index, "status"] = "busy"
                for km in chosen["reloc_km"]:
                    pickup_wait = BASE_PICKUP_WAIT_MIN + (float(km) / AVG_SPEED_KMH) * 60.0
                    total_wait_min += min(pickup_wait, MAX_WAIT_CAP_MIN)
            total_wait_min += unserved_zone * UNSERVED_WAIT_PENALTY_MIN
        busy_driver_slots += int(state.status.eq("busy").sum())
        total_driver_slots += len(state)
        # Completed rides become idle for the next 15-minute interval.
        state.loc[state.status.eq("busy"), "status"] = "idle"
    utilisation = 100.0 * busy_driver_slots / max(1, total_driver_slots)
    fill_rate = 100.0 * served / max(1, total_requests)
    unserved = total_requests - served
    wait = total_wait_min / total_requests if total_requests > 0 else 0.0
    return {
        "strategy": "Proactive" if proactive else "Reactive",
        "driver_utilisation_pct": round(utilisation, 2),
        "request_fill_rate_pct": round(fill_rate, 2),
        "avg_wait_min": round(wait, 2),
        "unserved_requests": int(unserved),
        "dead_mileage_km": round(dead_km, 1),
        "repositioning_cost_inr": round(cost, 2),
        "moves": moved,
    }


def evaluate(data_dir: str | Path = "data", output_path: str | Path = "data/metrics_comparison.csv") -> pd.DataFrame:
    """Run both strategies on the same input day and save their metrics."""
    root = Path(data_dir)
    demand = pd.read_csv(root / "mock_demand.csv", parse_dates=["timestamp"])
    drivers = pd.read_csv(root / "drivers.csv")
    distances = pd.read_csv(root / "zone_distances.csv", index_col="zone_id")
    results = pd.DataFrame([simulate(demand, drivers, distances, False), simulate(demand, drivers, distances, True)])
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    return results
