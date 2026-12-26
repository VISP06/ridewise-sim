"""Pipeline, schema, invariant, and metric checks for RideWise."""
from pathlib import Path
import pandas as pd
from src.generate_data import generate_data
from src.gap_analysis import analyze_supply_demand, save_gap_analysis
from src.evaluate_metrics import evaluate

EXPECTED_GAP_COLUMNS = [
    "timestamp",
    "zone_id",
    "predicted_demand",
    "available_supply",
    "gap",
    "zone_status",
    "target_quota",
]


def test_supply_demand_gaps_576_row_schema_and_timestamp(tmp_path: Path) -> None:
    generate_data(tmp_path, 42)
    demand = pd.read_csv(tmp_path / "mock_demand.csv", parse_dates=["timestamp"])
    drivers = pd.read_csv(tmp_path / "drivers.csv")
    out_path = tmp_path / "supply_demand_gaps.csv"
    save_gap_analysis(demand, drivers, out_path)

    gaps = pd.read_csv(out_path, parse_dates=["timestamp"])
    assert len(gaps) == 576
    assert list(gaps.columns) == EXPECTED_GAP_COLUMNS
    assert gaps["timestamp"].notna().all()
    assert gaps["timestamp"].nunique() == 96
    assert gaps["zone_id"].nunique() == 6
    assert set(gaps["zone_status"]) <= {"SHORTAGE", "SURPLUS", "BALANCED"}
    assert (gaps["gap"] == gaps["available_supply"] - gaps["predicted_demand"]).all()


def test_driver_schema_and_non_negative_counts(tmp_path: Path) -> None:
    generate_data(tmp_path, 42)
    drivers = pd.read_csv(tmp_path / "drivers.csv")
    demand = pd.read_csv(tmp_path / "mock_demand.csv", parse_dates=["timestamp"])
    assert list(drivers.columns) == [
        "driver_id",
        "current_zone",
        "status",
        "vehicle_type",
        "cost_per_km",
        "willingness_score",
        "max_reloc_km",
    ]
    assert len(drivers) == 120
    assert set(drivers["status"]) <= {"idle", "busy"}
    assert set(drivers["vehicle_type"]) <= {"fuel", "ev"}
    assert (drivers["cost_per_km"] >= 0).all()
    assert (drivers["max_reloc_km"] >= 0).all()
    assert ((drivers["willingness_score"] >= 0.0) & (drivers["willingness_score"] <= 1.0)).all()

    gaps = analyze_supply_demand(demand, drivers)
    assert (gaps["available_supply"] >= 0).all()
    assert (gaps["predicted_demand"] >= 0).all()
    assert (gaps["target_quota"] >= 0).all()

    metrics = evaluate(tmp_path, tmp_path / "metrics_comparison.csv")
    assert (metrics["unserved_requests"] >= 0).all()
    assert (metrics["moves"] >= 0).all()
    assert (metrics["dead_mileage_km"] >= 0).all()
    assert (metrics["repositioning_cost_inr"] >= 0).all()


def test_distance_matrix_is_symmetric_with_zero_diagonal(tmp_path: Path) -> None:
    generate_data(tmp_path, 42)
    dist_df = pd.read_csv(tmp_path / "zone_distances.csv", index_col="zone_id")
    assert list(dist_df.index) == list(dist_df.columns)
    matrix = dist_df.to_numpy()
    assert (matrix == matrix.T).all()
    assert (matrix.diagonal() == 0).all()
    assert (matrix >= 0).all()


def test_deterministic_seed_output(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    generate_data(a, 42)
    generate_data(b, 42)
    for name in ("zones.csv", "drivers.csv", "mock_demand.csv", "zone_distances.csv"):
        assert (a / name).read_bytes() == (b / name).read_bytes()
    metrics_a = evaluate(a, a / "metrics_comparison.csv")
    metrics_b = evaluate(b, b / "metrics_comparison.csv")
    pd.testing.assert_frame_equal(metrics_a, metrics_b)


def test_custom_demand_swap_in() -> None:
    drivers = pd.DataFrame({"current_zone": ["A", "B"], "status": ["idle", "idle"]})
    custom = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00", "2026-01-01 00:15"],
        "zone_id": ["A", "A"],
        "predicted_demand": [3, 4],
    })
    full = analyze_supply_demand(custom, drivers)
    assert list(full.columns) == EXPECTED_GAP_COLUMNS
    assert len(full) == 2
    assert list(full["zone_id"]) == ["A", "A"]
    assert list(full["available_supply"]) == [1, 1]
    assert list(full["gap"]) == [-2, -3]
    assert list(full["zone_status"]) == ["SHORTAGE", "SHORTAGE"]
    assert list(full["target_quota"]) == [1, 1]

    sliced = analyze_supply_demand(custom, drivers, horizon_slots=1)
    assert len(sliced) == 1
    assert sliced.loc[0, "predicted_demand"] == 3


def test_avg_wait_min_at_least_two_minutes(tmp_path: Path) -> None:
    generate_data(tmp_path, 42)
    metrics = evaluate(tmp_path, tmp_path / "metrics_comparison.csv")
    assert (metrics["avg_wait_min"] >= 2.0).all()


def test_percentage_metrics_bounded_zero_to_hundred(tmp_path: Path) -> None:
    generate_data(tmp_path, 42)
    metrics = evaluate(tmp_path, tmp_path / "metrics_comparison.csv")
    for col in ("driver_utilisation_pct", "request_fill_rate_pct"):
        assert (metrics[col] >= 0.0).all()
        assert (metrics[col] <= 100.0).all()
    assert not (metrics["driver_utilisation_pct"] == metrics["request_fill_rate_pct"]).all()
