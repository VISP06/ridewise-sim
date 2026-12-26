"""Shared rolling driver simulation and feasible relocation planner."""
from __future__ import annotations
from dataclasses import dataclass
import math
import pandas as pd

from src.constants import (
    AVG_SPEED_KMH,
    BASE_PICKUP_WAIT_MIN,
    BUSY,
    GAP_COLUMNS,
    GAP_DTYPES,
    IDLE,
    INTERVAL_MINUTES,
    MAX_WAIT_CAP_MIN,
    NEAR_INTEGER_TOLERANCE,
    UNSERVED_WAIT_PENALTY_MIN,
    WILLINGNESS_THRESHOLD,
)
from src.validation import validate_horizon_slots, zone_sort_key


def _whole_drivers(value: float) -> int:
    return int(math.ceil(float(value) - NEAR_INTEGER_TOLERANCE))


def _number(value: float, digits: int = 2) -> int | float:
    if abs(value - round(value)) <= NEAR_INTEGER_TOLERANCE:
        return int(round(value))
    return round(float(value), digits)


@dataclass(frozen=True)
class RelocationMove:
    """One concrete driver-to-shortage relocation chosen by the planner."""

    driver_index: int
    driver_id: object
    origin: object
    destination: object
    distance_km: float
    cost_per_km: float
    willingness_score: float
    total_cost: float


@dataclass
class RelocationPlan:
    """Feasible interval relocation plan and its per-target quotas."""

    moves: list[RelocationMove]
    quotas: dict[object, int]
    surpluses: dict[object, int]
    shortages: dict[object, int]

    @property
    def total_distance_km(self) -> float:
        return sum(move.distance_km for move in self.moves)

    @property
    def total_cost_inr(self) -> float:
        return sum(move.total_cost for move in self.moves)


@dataclass
class SimulationResult:
    """Metrics, optional gap rows, and concrete per-slot plans."""

    metrics: dict[str, object]
    gaps: pd.DataFrame | None = None
    plans: dict[pd.Timestamp, RelocationPlan] | None = None


def plan_relocations(
    state: pd.DataFrame,
    needs: dict[object, int],
    distances: pd.DataFrame | None = None,
) -> RelocationPlan:
    """Build and cost-sort concrete eligible driver-to-shortage edges."""
    all_zones = set(state["current_zone"]) | set(needs)
    idle_counts = (
        state.loc[state["status"].eq(IDLE)]
        .groupby("current_zone")
        .size()
        .astype(int)
        .to_dict()
    )
    demand = {zone: _whole_drivers(needs.get(zone, 0)) for zone in all_zones}
    surpluses = {
        zone: max(0, int(idle_counts.get(zone, 0)) - demand[zone])
        for zone in all_zones
    }
    shortages = {
        zone: max(0, demand[zone] - int(idle_counts.get(zone, 0)))
        for zone in needs
    }
    quotas = {zone: 0 for zone in needs}
    target_zones = [zone for zone, short in shortages.items() if short > 0]
    if not target_zones:
        return RelocationPlan([], quotas, surpluses, shortages)

    edges: list[tuple[tuple[object, ...], RelocationMove]] = []
    for idx, row in state.iterrows():
        if row["status"] != IDLE:
            continue
        willingness = float(row["willingness_score"])
        if willingness < WILLINGNESS_THRESHOLD:
            continue
        origin = row["current_zone"]
        if surpluses.get(origin, 0) <= 0:
            continue
        max_reloc_km = float(row["max_reloc_km"])
        cost_per_km = float(row["cost_per_km"])
        driver_id = row["driver_id"]
        for destination in target_zones:
            km = 0.0 if distances is None else float(distances.loc[origin, destination])
            if km > max_reloc_km:
                continue
            total_cost = km * cost_per_km
            move = RelocationMove(
                driver_index=int(idx),
                driver_id=driver_id,
                origin=origin,
                destination=destination,
                distance_km=km,
                cost_per_km=cost_per_km,
                willingness_score=willingness,
                total_cost=total_cost,
            )
            key = (
                total_cost,
                cost_per_km,
                -willingness,
                str(driver_id),
                zone_sort_key(origin),
                zone_sort_key(destination),
            )
            edges.append((key, move))

    edges.sort(key=lambda item: item[0])
    remaining_surplus = dict(surpluses)
    remaining_shortage = dict(shortages)
    used_drivers: set[int] = set()
    moves: list[RelocationMove] = []
    for _key, move in edges:
        if move.driver_index in used_drivers:
            continue
        if remaining_surplus.get(move.origin, 0) <= 0:
            continue
        if remaining_shortage.get(move.destination, 0) <= 0:
            continue
        used_drivers.add(move.driver_index)
        remaining_surplus[move.origin] -= 1
        remaining_shortage[move.destination] -= 1
        quotas[move.destination] = quotas.get(move.destination, 0) + 1
        moves.append(move)
    return RelocationPlan(moves, quotas, surpluses, shortages)


def _build_gap_frame(records: list[dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame.from_records(records, columns=GAP_COLUMNS)
    if frame.empty:
        return pd.DataFrame(
            {
                column: pd.Series(dtype=GAP_DTYPES[column])
                for column in GAP_COLUMNS
            },
            columns=GAP_COLUMNS,
        )
    for column, dtype in GAP_DTYPES.items():
        frame[column] = frame[column].astype(dtype)
    return frame[GAP_COLUMNS]


def _ordered_demand(demand: pd.DataFrame) -> pd.DataFrame:
    order = sorted(
        range(len(demand)),
        key=lambda i: (
            demand.iloc[i]["timestamp"],
            zone_sort_key(demand.iloc[i]["zone_id"]),
        ),
    )
    return demand.iloc[order].reset_index(drop=True)


def run_simulation(
    demand: pd.DataFrame,
    drivers: pd.DataFrame,
    distances: pd.DataFrame | None,
    *,
    proactive: bool,
    collect_gaps: bool = False,
    base_pickup_wait_min: float | None = None,
    lookahead_slots: int | None = None,
) -> SimulationResult:
    """Run the shared rolling interval state machine on validated inputs.

    ``lookahead_slots`` optionally plans proactive moves against the per-zone
    peak forecast across the current slot and the next ``lookahead_slots - 1``
    slots, while still serving only the current slot's demand. ``None`` (and
    ``1``) plans against current demand only, preserving default behavior.
    """
    lookahead_slots = validate_horizon_slots(lookahead_slots)
    state = drivers.reset_index(drop=True).copy()
    state["busy_until"] = state["status"].eq(BUSY).astype(int)
    state["reloc_km"] = 0.0
    base_wait = (
        BASE_PICKUP_WAIT_MIN
        if base_pickup_wait_min is None
        else float(base_pickup_wait_min)
    )

    total_requests = 0.0
    served = 0.0
    moved = 0
    busy_driver_slots = 0.0
    total_driver_slots = 0
    dead_km = 0.0
    repositioning_cost = 0.0
    total_wait_min = 0.0
    records: list[dict[str, object]] = []
    plans: dict[pd.Timestamp, RelocationPlan] = {}

    ordered = _ordered_demand(demand)
    groups = list(ordered.groupby("timestamp", sort=True))
    slot_needs: list[dict[object, int]] = [
        {
            row["zone_id"]: int(row["predicted_demand"])
            for _, row in interval.iterrows()
        }
        for _, interval in groups
    ]
    for slot, (timestamp, _interval) in enumerate(groups):
        state.loc[
            state["status"].eq(BUSY) & (state["busy_until"] <= slot), "status"
        ] = IDLE
        state.loc[state["status"].eq(IDLE), "busy_until"] = 0
        ongoing_busy = int(state["status"].eq(BUSY).sum())
        state["reloc_km"] = 0.0
        needs = slot_needs[slot]
        planning_needs = needs
        if lookahead_slots is not None and lookahead_slots > 1:
            window = slot_needs[slot : slot + lookahead_slots]
            zones = set().union(*(window_needs.keys() for window_needs in window))
            planning_needs = {
                zone: max(window_needs.get(zone, 0) for window_needs in window)
                for zone in zones
            }
        idle_counts = (
            state.loc[state["status"].eq(IDLE)]
            .groupby("current_zone")
            .size()
            .astype(int)
            .to_dict()
        )

        plan: RelocationPlan | None = None
        if proactive or collect_gaps:
            plan = plan_relocations(state, planning_needs, distances)
            plans[timestamp] = plan
        if collect_gaps and plan is not None:
            for zone in needs:
                supply = int(idle_counts.get(zone, 0))
                gap = supply - int(needs[zone])
                status = "SHORTAGE" if gap < 0 else ("SURPLUS" if gap > 0 else "BALANCED")
                records.append(
                    {
                        "timestamp": timestamp,
                        "zone_id": zone,
                        "predicted_demand": int(needs[zone]),
                        "available_supply": supply,
                        "gap": gap,
                        "zone_status": status,
                        "target_quota": int(plan.quotas.get(zone, 0)),
                    }
                )
        if plan is not None:
            for move in plan.moves:
                state.at[move.driver_index, "current_zone"] = move.destination
                state.at[move.driver_index, "reloc_km"] = move.distance_km
            if proactive:
                moved += len(plan.moves)
                dead_km += plan.total_distance_km
                repositioning_cost += plan.total_cost_inr

        interval_served = 0.0
        for zone, request_count in needs.items():
            request_total = float(request_count)
            available = state.loc[
                (state["current_zone"] == zone) & state["status"].eq(IDLE)
            ].sort_values("reloc_km", kind="mergesort")
            count = int(available.shape[0])
            served_zone = min(float(count), request_total)
            unserved_zone = max(0.0, request_total - served_zone)
            served += served_zone
            total_requests += request_total
            interval_served += served_zone
            if served_zone > 0:
                used = min(count, _whole_drivers(served_zone))
                chosen = available.iloc[:used]
                state.loc[chosen.index, "status"] = BUSY
                pickup_wait = min(
                    MAX_WAIT_CAP_MIN,
                    base_wait + (0.0 / AVG_SPEED_KMH) * 60.0,
                )
                service_slots = max(
                    1, int(math.ceil(pickup_wait / INTERVAL_MINUTES))
                )
                state.loc[chosen.index, "busy_until"] = slot + service_slots
                total_wait_min += served_zone * pickup_wait
            total_wait_min += unserved_zone * UNSERVED_WAIT_PENALTY_MIN
        busy_driver_slots += ongoing_busy + interval_served
        total_driver_slots += len(state)

    utilisation = 100.0 * busy_driver_slots / max(1, total_driver_slots)
    fill_rate = 100.0 * served / total_requests if total_requests > 0 else 0.0
    unserved = total_requests - served
    wait = total_wait_min / total_requests if total_requests > 0 else 0.0
    metrics = {
        "strategy": "Proactive" if proactive else "Reactive",
        "driver_utilisation_pct": round(utilisation, 2),
        "request_fill_rate_pct": round(fill_rate, 2),
        "avg_wait_min": round(wait, 2),
        "unserved_requests": _number(unserved),
        "dead_mileage_km": round(dead_km, 1),
        "repositioning_cost_inr": round(repositioning_cost, 2),
        "moves": moved,
    }
    return SimulationResult(
        metrics,
        _build_gap_frame(records) if collect_gaps else None,
        plans or None,
    )
