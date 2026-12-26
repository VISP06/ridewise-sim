"""Pipeline, schema, invariant, and metric checks for RideWise."""
from pathlib import Path
import pandas as pd
import pytest
from src.generate_data import generate_data
from src.gap_analysis import analyze_supply_demand, save_gap_analysis
from src.evaluate_metrics import evaluate, simulate

EXPECTED_GAP_COLUMNS = [
    "timestamp",
    "zone_id",
    "predicted_demand",
    "available_supply",
    "gap",
    "zone_status",
    "target_quota",
]


def _values(value: object, count: int) -> list[object]:
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value] * count


def make_drivers(
    current_zones: list[object],
    statuses: object = "idle",
    *,
    cost_per_km: object = 5.0,
    willingness_score: object = 1.0,
    max_reloc_km: object = 10.0,
    vehicle_type: object = "ev",
    driver_ids: list[object] | None = None,
) -> pd.DataFrame:
    count = len(current_zones)
    return pd.DataFrame({
        "driver_id": driver_ids if driver_ids is not None else [f"D{i}" for i in range(1, count + 1)],
        "current_zone": current_zones,
        "status": _values(statuses, count),
        "vehicle_type": _values(vehicle_type, count),
        "cost_per_km": _values(cost_per_km, count),
        "willingness_score": _values(willingness_score, count),
        "max_reloc_km": _values(max_reloc_km, count),
    })


def make_distances(zones: list[object], values: list[list[float]] | None = None) -> pd.DataFrame:
    if values is None:
        values = [[0.0] * len(zones) for _ in zones]
    return pd.DataFrame(
        values,
        index=pd.Index(zones, name="zone_id"),
        columns=zones,
    )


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
    drivers = make_drivers(["A", "B"])
    distances = make_distances(["A", "B"], [[0.0, 5.0], [5.0, 0.0]])
    custom = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00", "2026-01-01 00:15"],
        "zone_id": ["A", "A"],
        "predicted_demand": [3, 4],
    })
    full = analyze_supply_demand(custom, drivers, distances_df=distances)
    assert list(full.columns) == EXPECTED_GAP_COLUMNS
    assert len(full) == 2
    assert list(full["zone_id"]) == ["A", "A"]
    assert list(full["available_supply"]) == [1, 2]
    assert list(full["gap"]) == [-2, -2]
    assert list(full["zone_status"]) == ["SHORTAGE", "SHORTAGE"]
    assert list(full["target_quota"]) == [1, 0]

    sliced = analyze_supply_demand(
        custom, drivers, horizon_slots=1, distances_df=distances
    )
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


def test_horizon_slots_selects_first_n_intervals_from_unaligned_start() -> None:
    drivers = make_drivers(["A"])
    distances = make_distances(["A"])
    custom = pd.DataFrame({
        "timestamp": ["2026-01-01 08:40", "2026-01-01 08:10", "2026-01-01 08:25"],
        "zone_id": ["A", "A", "A"],
        "predicted_demand": [3, 1, 2],
    })
    sliced = analyze_supply_demand(custom, drivers, horizon_slots=2, distances_df=distances)
    assert list(sliced["timestamp"].astype(str)) == [
        "2026-01-01 08:10:00",
        "2026-01-01 08:25:00",
    ]
    assert list(sliced["predicted_demand"]) == [1, 2]


def test_horizon_slots_selects_first_n_present_intervals_with_gaps() -> None:
    drivers = make_drivers(["A"])
    distances = make_distances(["A"])
    custom = pd.DataFrame({
        "timestamp": ["2026-01-01 08:10", "2026-01-01 08:40", "2026-01-01 08:55"],
        "zone_id": ["A", "A", "A"],
        "predicted_demand": [1, 2, 3],
    })
    sliced = analyze_supply_demand(custom, drivers, horizon_slots=2, distances_df=distances)
    assert list(sliced["timestamp"].astype(str)) == [
        "2026-01-01 08:10:00",
        "2026-01-01 08:40:00",
    ]
    assert list(sliced["predicted_demand"]) == [1, 2]


@pytest.mark.parametrize("bad_horizon", [0, -1, 1.5, True, "2"])
def test_horizon_slots_must_be_positive_integer(bad_horizon: object) -> None:
    drivers = make_drivers(["A"])
    distances = make_distances(["A"])
    custom = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00"],
        "zone_id": ["A"],
        "predicted_demand": [1],
    })
    with pytest.raises(ValueError):
        analyze_supply_demand(
            custom, drivers, horizon_slots=bad_horizon, distances_df=distances  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("bad_demand", [-1, float("nan"), float("inf")])
def test_invalid_demand_is_rejected_by_gap_analysis_and_simulation(bad_demand: float) -> None:
    drivers = make_drivers(["A"])
    demand = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00"],
        "zone_id": ["A"],
        "predicted_demand": [bad_demand],
    })
    distances = make_distances(["A"])
    with pytest.raises(ValueError):
        analyze_supply_demand(demand, drivers, distances_df=distances)
    with pytest.raises(ValueError):
        simulate(demand, drivers, distances, proactive=False)


def test_simulation_rejects_duplicate_zone_rows_within_interval() -> None:
    drivers = make_drivers(["A"])
    demand = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00", "2026-01-01 00:00"],
        "zone_id": ["A", "A"],
        "predicted_demand": [1, 1],
    })
    distances = make_distances(["A"])
    with pytest.raises(ValueError):
        analyze_supply_demand(demand, drivers, distances_df=distances)
    with pytest.raises(ValueError):
        simulate(demand, drivers, distances, proactive=False)


def test_proactive_quota_uses_rolling_idle_state_not_initial_snapshot() -> None:
    drivers = pd.DataFrame({
        "driver_id": ["D1", "D2", "D3", "D4"],
        "current_zone": ["B", "B", "B", "B"],
        "status": ["idle", "idle", "busy", "busy"],
        "vehicle_type": ["ev"] * 4,
        "cost_per_km": [5.0] * 4,
        "willingness_score": [1.0] * 4,
        "max_reloc_km": [10] * 4,
    })
    distances = pd.DataFrame(
        [[0.0, 5.0], [5.0, 0.0]],
        index=pd.Index(["A", "B"], name="zone_id"),
        columns=["A", "B"],
    )
    demand = pd.DataFrame({
        "timestamp": [
            "2026-01-01 00:00",
            "2026-01-01 00:00",
            "2026-01-01 00:15",
            "2026-01-01 00:15",
        ],
        "zone_id": ["A", "B", "A", "B"],
        "predicted_demand": [0, 0, 4, 0],
    })
    result = simulate(demand, drivers, distances, proactive=True)
    # By 00:15 the two initially busy B drivers have completed their prior rides,
    # so all four B-based idle drivers can be repositioned into A.
    assert result["moves"] == 4
    assert result["dead_mileage_km"] == 20.0
    assert result["unserved_requests"] == 0


def test_gap_analysis_tracks_rolling_supply_and_releases_busy_drivers() -> None:
    drivers = make_drivers(["A", "A"], ["idle", "busy"])
    distances = make_distances(["A"])
    demand = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00", "2026-01-01 00:15"],
        "zone_id": ["A", "A"],
        "predicted_demand": [1, 1],
    })
    gaps = analyze_supply_demand(demand, drivers, distances_df=distances)
    assert list(gaps["available_supply"]) == [1, 2]
    assert list(gaps["gap"]) == [0, 1]
    assert list(gaps["zone_status"]) == ["BALANCED", "SURPLUS"]


def test_gap_analysis_shared_surplus_quota_does_not_over_pull() -> None:
    drivers = make_drivers(["C"] * 7)
    distances = make_distances(
        ["A", "B", "C"],
        [[0.0, 10.0, 5.0], [10.0, 0.0, 5.0], [5.0, 5.0, 0.0]],
    )
    demand = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00"] * 3,
        "zone_id": ["A", "B", "C"],
        "predicted_demand": [5, 5, 0],
    })
    gaps = analyze_supply_demand(demand, drivers, distances_df=distances)
    assert list(gaps["target_quota"]) == [5, 2, 0]
    assert gaps["target_quota"].sum() <= 7


def test_gap_analysis_shared_surplus_invariant_on_checked_in_1845_slice(tmp_path: Path) -> None:
    generate_data(tmp_path, 42)
    demand = pd.read_csv(tmp_path / "mock_demand.csv", parse_dates=["timestamp"])
    drivers = pd.read_csv(tmp_path / "drivers.csv")
    gaps = analyze_supply_demand(demand, drivers)
    slice_1845 = gaps[gaps["timestamp"].astype(str) == "2026-01-15 18:45:00"]
    surplus = slice_1845.loc[slice_1845["gap"] > 0, "gap"].sum()
    assert slice_1845["target_quota"].sum() <= surplus


def test_fractional_demand_is_ceiled_consistently_in_both_apis() -> None:
    drivers = make_drivers(["A"] * 5)
    scarce = drivers.iloc[:3]
    distances = make_distances(["A"])
    raw_demand = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00"],
        "zone_id": ["A"],
        "predicted_demand": [3.9],
    })
    gaps = analyze_supply_demand(raw_demand, drivers, distances_df=distances)
    assert gaps.loc[0, "predicted_demand"] == 4
    assert str(gaps["predicted_demand"].dtype) == "int64"
    assert gaps.loc[0, "gap"] == 1
    assert gaps.loc[0, "zone_status"] == "SURPLUS"
    assert gaps.loc[0, "target_quota"] == 0

    scarce_gaps = analyze_supply_demand(raw_demand, scarce, distances_df=distances)
    assert scarce_gaps.loc[0, "predicted_demand"] == 4
    assert scarce_gaps.loc[0, "gap"] == -1
    assert scarce_gaps.loc[0, "zone_status"] == "SHORTAGE"

    result = simulate(raw_demand, drivers, distances, proactive=False)
    assert result["request_fill_rate_pct"] == 100.0
    assert result["unserved_requests"] == 0
    assert result["avg_wait_min"] == 4.0

    scarce_result = simulate(raw_demand, scarce, distances, proactive=False)
    assert scarce_result["request_fill_rate_pct"] == 75.0
    assert scarce_result["unserved_requests"] == 1
    assert scarce_result["avg_wait_min"] == 6.75


def test_near_integer_float_demand_is_balanced_not_phantom_shortage() -> None:
    drivers = make_drivers(["A"] * 10)
    distances = make_distances(["A"])
    demand = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00"],
        "zone_id": ["A"],
        "predicted_demand": [10.000000000000002],
    })
    gaps = analyze_supply_demand(demand, drivers, distances_df=distances)
    assert gaps.loc[0, "predicted_demand"] == 10
    assert gaps.loc[0, "zone_status"] == "BALANCED"
    assert gaps.loc[0, "target_quota"] == 0
    result = simulate(demand, drivers, distances, proactive=False)
    assert result["unserved_requests"] == 0


def test_proactive_passenger_wait_excludes_repositioning_distance() -> None:
    drivers = pd.DataFrame({
        "driver_id": ["D1"],
        "current_zone": ["A"],
        "status": ["idle"],
        "vehicle_type": ["ev"],
        "cost_per_km": [5.0],
        "willingness_score": [1.0],
        "max_reloc_km": [10],
    })
    distances = pd.DataFrame(
        [[0.0, 5.0], [5.0, 0.0]],
        index=pd.Index(["A", "B"], name="zone_id"),
        columns=["A", "B"],
    )
    demand = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00"],
        "zone_id": ["B"],
        "predicted_demand": [1],
    })
    result = simulate(demand, drivers, distances, proactive=True)
    assert result["moves"] == 1
    assert result["dead_mileage_km"] == 5.0
    assert result["repositioning_cost_inr"] == 25.0
    assert result["avg_wait_min"] == 4.0


def test_busy_lifecycle_does_not_blindly_clear_all_busy_drivers() -> None:
    drivers = pd.DataFrame({
        "driver_id": ["D1", "D2"],
        "current_zone": ["A", "A"],
        "status": ["idle", "busy"],
        "vehicle_type": ["ev", "ev"],
        "cost_per_km": [5.0, 5.0],
        "willingness_score": [1.0, 1.0],
        "max_reloc_km": [10, 10],
    })
    distances = pd.DataFrame(
        [[0.0]], index=pd.Index(["A"], name="zone_id"), columns=["A"]
    )
    demand = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00", "2026-01-01 00:15"],
        "zone_id": ["A", "A"],
        "predicted_demand": [2, 2],
    })
    result = simulate(demand, drivers, distances, proactive=False)
    assert result["unserved_requests"] == 1
    # Both drivers are busy in slot 0 (one pre-busy, one assigned) and both are
    # available again in slot 1, so two requests are served there.
    assert result["request_fill_rate_pct"] == 75.0
    assert result["driver_utilisation_pct"] == 100.0


def test_shared_validation_and_constants_modules_exist() -> None:
    from src import constants, validation

    assert constants.SEED == 42
    assert constants.INTERVAL_MINUTES == 15
    assert constants.WILLINGNESS_THRESHOLD == 0.5
    assert constants.GAP_COLUMNS == EXPECTED_GAP_COLUMNS
    with pytest.raises(ValueError):
        validation.validate_demand(
            pd.DataFrame({"timestamp": ["2026-01-01"], "zone_id": ["A"]}),
            known_zones={"A"},
        )


def test_demo_preserves_plugged_in_forecast_without_regenerate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    generate_data(tmp_path, 42)
    custom = pd.DataFrame({
        "timestamp": ["2026-01-15 00:00"],
        "zone_id": ["Majestic"],
        "predicted_demand": [7],
    })
    forecast_path = tmp_path / "mock_demand.csv"
    custom.to_csv(forecast_path, index=False)
    before = forecast_path.read_bytes()
    import run_demo

    monkeypatch.setattr(run_demo, "DATA_DIR", tmp_path)
    run_demo.main([])
    assert forecast_path.read_bytes() == before


def test_proactive_validation_rejects_unknown_driver_zone() -> None:
    drivers = pd.DataFrame({
        "driver_id": ["D1"],
        "current_zone": ["Mars"],
        "status": ["idle"],
        "vehicle_type": ["ev"],
        "cost_per_km": [5.0],
        "willingness_score": [1.0],
        "max_reloc_km": [10],
    })
    distances = pd.DataFrame(
        [[0.0]], index=pd.Index(["A"], name="zone_id"), columns=["A"]
    )
    demand = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00"],
        "zone_id": ["A"],
        "predicted_demand": [1],
    })
    with pytest.raises(ValueError):
        simulate(demand, drivers, distances, proactive=True)


def test_proactive_treats_idle_drivers_in_zone_without_demand_row_as_surplus() -> None:
    drivers = pd.DataFrame({
        "driver_id": ["D1"],
        "current_zone": ["A"],
        "status": ["idle"],
        "vehicle_type": ["ev"],
        "cost_per_km": [5.0],
        "willingness_score": [1.0],
        "max_reloc_km": [10],
    })
    distances = pd.DataFrame(
        [[0.0, 5.0], [5.0, 0.0]],
        index=pd.Index(["A", "B"], name="zone_id"),
        columns=["A", "B"],
    )
    demand = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00"],
        "zone_id": ["B"],
        "predicted_demand": [1],
    })
    result = simulate(demand, drivers, distances, proactive=True)
    assert result["moves"] == 1
    assert result["dead_mileage_km"] == 5.0
    assert result["unserved_requests"] == 0


def test_proactive_moves_lower_cost_eligible_driver_first() -> None:
    drivers = pd.DataFrame({
        "driver_id": ["D1", "D2"],
        "current_zone": ["A", "A"],
        "status": ["idle", "idle"],
        "vehicle_type": ["fuel", "ev"],
        "cost_per_km": [12.0, 4.0],
        "willingness_score": [0.95, 0.6],
        "max_reloc_km": [10, 10],
    })
    distances = pd.DataFrame(
        [[0.0, 5.0], [5.0, 0.0]],
        index=pd.Index(["A", "B"], name="zone_id"),
        columns=["A", "B"],
    )
    demand = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00", "2026-01-01 00:00"],
        "zone_id": ["A", "B"],
        "predicted_demand": [1, 1],
    })
    result = simulate(demand, drivers, distances, proactive=True)
    assert result["moves"] == 1
    assert result["dead_mileage_km"] == 5.0
    assert result["repositioning_cost_inr"] == 20.0

def test_validate_distances_enforces_symmetric_zero_diagonal_contract() -> None:
    from src.validation import validate_distances

    asymmetric = pd.DataFrame(
        [[0.0, 2.0], [1.0, 0.0]],
        index=pd.Index(["A", "B"], name="zone_id"),
        columns=["A", "B"],
    )
    nonzero_diagonal = pd.DataFrame(
        [[0.1, 2.0], [2.0, 0.0]],
        index=pd.Index(["A", "B"], name="zone_id"),
        columns=["A", "B"],
    )
    with pytest.raises(ValueError):
        validate_distances(asymmetric)
    with pytest.raises(ValueError):
        validate_distances(nonzero_diagonal)

    valid = pd.DataFrame(
        [[0.0, 2.0], [2.0, 0.0]],
        index=pd.Index(["A", "B"], name="zone_id"),
        columns=["A", "B"],
    )
    assert validate_distances(valid) is valid


def test_validation_rejects_boolean_numeric_values() -> None:
    from src.validation import validate_demand, validate_drivers

    demand = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00"],
        "zone_id": ["A"],
        "predicted_demand": [True],
    })
    drivers = pd.DataFrame({
        "current_zone": ["A"],
        "status": ["idle"],
        "cost_per_km": [True],
    })
    with pytest.raises(ValueError):
        validate_demand(demand)
    with pytest.raises(ValueError):
        validate_drivers(drivers)


def test_gap_analysis_handles_numeric_zone_labels() -> None:
    drivers = make_drivers([1, 1], ["idle", "busy"])
    distances = make_distances([1])
    demand = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00", "2026-01-01 00:15"],
        "zone_id": [1, 1],
        "predicted_demand": [1, 1],
    })
    gaps = analyze_supply_demand(demand, drivers, distances_df=distances)
    assert list(gaps["zone_id"]) == [1, 1]
    assert list(gaps["available_supply"]) == [1, 2]
    assert list(gaps["gap"]) == [0, 1]


def test_busy_lifecycle_holds_driver_for_service_duration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.evaluate_metrics as evaluate_metrics

    monkeypatch.setattr(evaluate_metrics, "BASE_PICKUP_WAIT_MIN", 20.0)
    drivers = pd.DataFrame({
        "driver_id": ["D1"],
        "current_zone": ["A"],
        "status": ["idle"],
        "vehicle_type": ["ev"],
        "cost_per_km": [5.0],
        "willingness_score": [1.0],
        "max_reloc_km": [10],
    })
    distances = pd.DataFrame(
        [[0.0]], index=pd.Index(["A"], name="zone_id"), columns=["A"]
    )
    demand = pd.DataFrame({
        "timestamp": [
            "2026-01-01 00:00",
            "2026-01-01 00:15",
            "2026-01-01 00:30",
            "2026-01-01 00:45",
        ],
        "zone_id": ["A"] * 4,
        "predicted_demand": [1, 1, 1, 1],
    })
    result = simulate(demand, drivers, distances, proactive=False)
    assert result["request_fill_rate_pct"] == 50.0
    assert result["unserved_requests"] == 2
    assert result["avg_wait_min"] == 17.5
    assert result["driver_utilisation_pct"] == 100.0


def test_proactive_allows_exact_max_relocation_distance() -> None:
    drivers = pd.DataFrame({
        "driver_id": ["D1"],
        "current_zone": ["A"],
        "status": ["idle"],
        "vehicle_type": ["ev"],
        "cost_per_km": [5.0],
        "willingness_score": [1.0],
        "max_reloc_km": [5.0],
    })
    distances = pd.DataFrame(
        [[0.0, 5.0], [5.0, 0.0]],
        index=pd.Index(["A", "B"], name="zone_id"),
        columns=["A", "B"],
    )
    demand = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00"],
        "zone_id": ["B"],
        "predicted_demand": [1],
    })
    result = simulate(demand, drivers, distances, proactive=True)
    assert result["moves"] == 1
    assert result["dead_mileage_km"] == 5.0
    assert result["unserved_requests"] == 0


def test_demo_regenerate_overwrites_custom_forecast_with_seed_42(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    generate_data(tmp_path, 42)
    fresh = tmp_path / "fresh"
    generate_data(fresh, 42)
    forecast_path = tmp_path / "mock_demand.csv"
    forecast_path.write_text(
        "timestamp,zone_id,predicted_demand\n2026-01-01 00:00,Majestic,9\n",
        encoding="utf-8",
    )
    import run_demo

    monkeypatch.setattr(run_demo, "DATA_DIR", tmp_path)
    run_demo.main(["--regenerate"])
    assert forecast_path.read_bytes() == (fresh / "mock_demand.csv").read_bytes()

def test_sub_one_fractional_demand_is_ceiled_in_both_apis() -> None:
    drivers = make_drivers(["B"])
    distances = make_distances(["A", "B"], [[0.0, 5.0], [5.0, 0.0]])
    demand = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00", "2026-01-01 00:00"],
        "zone_id": ["A", "B"],
        "predicted_demand": [0.2, 0.3],
    })
    gaps = analyze_supply_demand(demand, drivers, distances_df=distances)
    assert list(gaps["predicted_demand"]) == [1, 1]
    assert list(gaps["available_supply"]) == [0, 1]
    assert list(gaps["gap"]) == [-1, 0]
    assert list(gaps["target_quota"]) == [0, 0]
    result = simulate(demand, drivers, distances, proactive=False)
    assert result["request_fill_rate_pct"] == 50.0
    assert result["unserved_requests"] == 1
    assert result["avg_wait_min"] == 9.5


def test_validate_distances_rejects_boolean_values() -> None:
    from src.validation import validate_distances

    distances = pd.DataFrame(
        [[False, True], [True, False]],
        index=pd.Index(["A", "B"], name="zone_id"),
        columns=["A", "B"],
    )
    with pytest.raises(ValueError):
        validate_distances(distances)


def test_gap_analysis_orders_numeric_shortage_zones_numerically() -> None:
    drivers = make_drivers([3] * 7)
    zones = [2, 3, 10]
    distances = pd.DataFrame(
        [[0.0, 1.0, 5.0], [1.0, 0.0, 5.0], [5.0, 5.0, 0.0]],
        index=pd.Index(zones, name="zone_id"),
        columns=zones,
    )
    demand = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00", "2026-01-01 00:00"],
        "zone_id": [10, 2],
        "predicted_demand": [5, 5],
    })
    gaps = analyze_supply_demand(demand, drivers, distances_df=distances)
    assert list(gaps["zone_id"]) == [2, 10]
    assert list(gaps["target_quota"]) == [5, 2]


def test_proactive_simulation_orders_numeric_shortage_zones_numerically() -> None:
    drivers = pd.DataFrame({
        "driver_id": [f"D{i}" for i in range(7)],
        "current_zone": [3] * 7,
        "status": ["idle"] * 7,
        "vehicle_type": ["ev"] * 7,
        "cost_per_km": [5.0] * 7,
        "willingness_score": [1.0] * 7,
        "max_reloc_km": [10] * 7,
    })
    zones = [2, 3, 10]
    distances = pd.DataFrame(
        [[0.0, 1.0, 5.0], [1.0, 0.0, 5.0], [5.0, 5.0, 0.0]],
        index=pd.Index(zones, name="zone_id"),
        columns=zones,
    )
    demand = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00", "2026-01-01 00:00"],
        "zone_id": [10, 2],
        "predicted_demand": [5, 5],
    })
    result = simulate(demand, drivers, distances, proactive=True)
    assert result["moves"] == 7
    assert result["dead_mileage_km"] == 15.0
    assert result["repositioning_cost_inr"] == 75.0

def test_proactive_unreachable_shortage_does_not_starve_reachable_zone() -> None:
    drivers = pd.DataFrame({
        "driver_id": ["D1", "D2", "D3"],
        "current_zone": ["C"] * 3,
        "status": ["idle"] * 3,
        "vehicle_type": ["ev"] * 3,
        "cost_per_km": [5.0] * 3,
        "willingness_score": [1.0] * 3,
        "max_reloc_km": [10.0] * 3,
    })
    distances = pd.DataFrame(
        [[0.0, 10.0, 20.0], [10.0, 0.0, 5.0], [20.0, 5.0, 0.0]],
        index=pd.Index(["A", "B", "C"], name="zone_id"),
        columns=["A", "B", "C"],
    )
    demand = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00"] * 3,
        "zone_id": ["A", "B", "C"],
        "predicted_demand": [3, 2, 0],
    })
    result = simulate(demand, drivers, distances, proactive=True)
    assert result["moves"] == 2
    assert result["dead_mileage_km"] == 10.0
    assert result["repositioning_cost_inr"] == 50.0
    assert result["unserved_requests"] == 3


def test_gap_analysis_quota_respects_reachability_when_distances_supplied() -> None:
    drivers = pd.DataFrame({
        "driver_id": ["D1", "D2", "D3"],
        "current_zone": ["C"] * 3,
        "status": ["idle"] * 3,
        "vehicle_type": ["ev"] * 3,
        "cost_per_km": [5.0] * 3,
        "willingness_score": [1.0] * 3,
        "max_reloc_km": [10.0] * 3,
    })
    distances = pd.DataFrame(
        [[0.0, 10.0, 20.0], [10.0, 0.0, 5.0], [20.0, 5.0, 0.0]],
        index=pd.Index(["A", "B", "C"], name="zone_id"),
        columns=["A", "B", "C"],
    )
    demand = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00"] * 3,
        "zone_id": ["A", "B", "C"],
        "predicted_demand": [3, 2, 0],
    })
    gaps = analyze_supply_demand(demand, drivers, distances_df=distances)
    assert list(gaps["target_quota"]) == [0, 2, 0]
    assert gaps["target_quota"].sum() <= gaps.loc[gaps["gap"] > 0, "gap"].sum()


def test_gap_analysis_quota_excludes_unwilling_and_too_far_drivers() -> None:
    drivers = pd.DataFrame({
        "driver_id": ["D1", "D2", "D3"],
        "current_zone": ["C"] * 3,
        "status": ["idle"] * 3,
        "vehicle_type": ["ev"] * 3,
        "cost_per_km": [5.0] * 3,
        "willingness_score": [0.49, 1.0, 0.5],
        "max_reloc_km": [10.0, 4.0, 5.0],
    })
    distances = pd.DataFrame(
        [[0.0, 5.0], [5.0, 0.0]],
        index=pd.Index(["B", "C"], name="zone_id"),
        columns=["B", "C"],
    )
    demand = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00", "2026-01-01 00:00"],
        "zone_id": ["B", "C"],
        "predicted_demand": [2, 0],
    })
    gaps = analyze_supply_demand(demand, drivers, distances_df=distances)
    assert list(gaps["target_quota"]) == [1, 0]


def test_gap_analysis_validates_zones_when_distances_supplied() -> None:
    drivers = make_drivers(["A"])
    distances = make_distances(["A"])
    demand = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00"],
        "zone_id": ["Mars"],
        "predicted_demand": [1],
    })
    with pytest.raises(ValueError):
        analyze_supply_demand(demand, drivers, distances_df=distances)
    with pytest.raises(ValueError):
        simulate(demand, drivers, distances, proactive=False)


def test_simulation_normalizes_unsorted_non_padded_timestamps() -> None:
    drivers = pd.DataFrame({
        "driver_id": ["D1"],
        "current_zone": ["A"],
        "status": ["idle"],
        "vehicle_type": ["ev"],
        "cost_per_km": [5.0],
        "willingness_score": [1.0],
        "max_reloc_km": [10.0],
    })
    distances = pd.DataFrame(
        [[0.0, 5.0], [5.0, 0.0]],
        index=pd.Index(["A", "B"], name="zone_id"),
        columns=["A", "B"],
    )
    demand = pd.DataFrame({
        "timestamp": ["2026-01-15 10:00", "2026-01-15 9:00"],
        "zone_id": ["B", "A"],
        "predicted_demand": [2, 1],
    })
    result = simulate(demand, drivers, distances, proactive=True)
    assert result["moves"] == 1
    assert result["dead_mileage_km"] == 5.0
    assert result["request_fill_rate_pct"] == pytest.approx(66.67)
    assert result["unserved_requests"] == 1
    assert result["avg_wait_min"] == pytest.approx(7.67)


def test_empty_demand_and_empty_drivers_edge_cases() -> None:
    full_drivers = make_drivers(["A"])
    distances = make_distances(["A"])
    empty_demand = pd.DataFrame({
        "timestamp": pd.Series(dtype="datetime64[ns]"),
        "zone_id": pd.Series(dtype="str"),
        "predicted_demand": pd.Series(dtype="float64"),
    })
    gaps = analyze_supply_demand(empty_demand, full_drivers, distances_df=distances)
    assert list(gaps.columns) == EXPECTED_GAP_COLUMNS
    assert len(gaps) == 0
    assert str(gaps["timestamp"].dtype) == "datetime64[ns]"
    assert str(gaps["predicted_demand"].dtype) == "int64"
    assert str(gaps["target_quota"].dtype) == "int64"
    assert str(gaps["available_supply"].dtype) == "int64"
    assert str(gaps["gap"].dtype) == "int64"
    assert str(gaps["zone_id"].dtype) in {"object", "string", "str"}
    assert str(gaps["zone_status"].dtype) in {"object", "string", "str"}
    for proactive in (False, True):
        metrics = simulate(empty_demand, full_drivers, distances, proactive=proactive)
        assert metrics["request_fill_rate_pct"] == 0.0
        assert metrics["avg_wait_min"] == 0.0
        assert metrics["unserved_requests"] == 0
        assert metrics["moves"] == 0

    demand = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00"],
        "zone_id": ["A"],
        "predicted_demand": [1],
    })
    no_drivers = full_drivers.iloc[0:0]
    gaps = analyze_supply_demand(demand, no_drivers, distances_df=distances)
    assert list(gaps["available_supply"]) == [0]
    assert list(gaps["target_quota"]) == [0]
    result = simulate(demand, no_drivers, distances, proactive=False)
    assert result["driver_utilisation_pct"] == 0.0
    assert result["request_fill_rate_pct"] == 0.0
    assert result["avg_wait_min"] == 15.0
    assert result["unserved_requests"] == 1


def test_library_default_paths_are_repo_anchored() -> None:
    from src import evaluate_metrics, gap_analysis, generate_data

    repo_data = Path(__file__).resolve().parents[1] / "data"
    assert Path(generate_data.DEFAULT_OUTPUT_DIR).resolve() == repo_data
    assert Path(gap_analysis.DEFAULT_GAP_OUTPUT_PATH).resolve() == repo_data / "supply_demand_gaps.csv"
    assert Path(evaluate_metrics.DEFAULT_DATA_DIR).resolve() == repo_data
    assert Path(evaluate_metrics.DEFAULT_METRICS_PATH).resolve() == repo_data / "metrics_comparison.csv"


def test_checked_in_data_matches_seed_42_regeneration(tmp_path: Path) -> None:
    repo_data = Path(__file__).resolve().parents[1] / "data"
    generate_data(tmp_path, 42)
    for name in ("zones.csv", "drivers.csv", "zone_distances.csv", "mock_demand.csv"):
        assert (tmp_path / name).read_bytes() == (repo_data / name).read_bytes()
    demand = pd.read_csv(tmp_path / "mock_demand.csv", parse_dates=["timestamp"])
    drivers = pd.read_csv(tmp_path / "drivers.csv")
    distances = pd.read_csv(tmp_path / "zone_distances.csv", index_col="zone_id")
    save_gap_analysis(
        demand,
        drivers,
        tmp_path / "supply_demand_gaps.csv",
        distances_df=distances,
    )
    assert (tmp_path / "supply_demand_gaps.csv").read_bytes() == (
        repo_data / "supply_demand_gaps.csv"
    ).read_bytes()
    evaluate(tmp_path, tmp_path / "metrics_comparison.csv")
    assert (tmp_path / "metrics_comparison.csv").read_bytes() == (
        repo_data / "metrics_comparison.csv"
    ).read_bytes()


@pytest.mark.parametrize(
    "case",
    ["missing_timestamp", "missing_demand", "invalid_timestamp", "unknown_zone", "duplicate"],
)
def test_invalid_demand_schema_cases_rejected_by_both_apis(case: str) -> None:
    drivers = make_drivers(["A"])
    distances = make_distances(["A"])
    if case == "missing_timestamp":
        demand = pd.DataFrame({"zone_id": ["A"], "predicted_demand": [1]})
    elif case == "missing_demand":
        demand = pd.DataFrame({"timestamp": ["2026-01-01 00:00"], "zone_id": ["A"]})
    elif case == "invalid_timestamp":
        demand = pd.DataFrame({
            "timestamp": ["not-a-timestamp"],
            "zone_id": ["A"],
            "predicted_demand": [1],
        })
    elif case == "unknown_zone":
        demand = pd.DataFrame({
            "timestamp": ["2026-01-01 00:00"],
            "zone_id": ["Mars"],
            "predicted_demand": [1],
        })
    else:
        demand = pd.DataFrame({
            "timestamp": ["2026-01-01 00:00", "2026-01-01 00:00"],
            "zone_id": ["A", "A"],
            "predicted_demand": [1, 1],
        })
    with pytest.raises(ValueError):
        analyze_supply_demand(demand, drivers, distances_df=distances)
    with pytest.raises(ValueError):
        simulate(demand, drivers, distances, proactive=False)


def test_no_distance_apis_require_canonical_zones_and_accept_them() -> None:
    drivers = make_drivers(["Majestic"])
    demand = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00"],
        "zone_id": ["Majestic"],
        "predicted_demand": [1],
    })
    gaps = analyze_supply_demand(demand, drivers)
    assert list(gaps["predicted_demand"]) == [1]
    assert list(gaps["zone_status"]) == ["BALANCED"]
    for proactive in (False, True):
        result = simulate(demand, drivers, None, proactive=proactive)
        assert result["request_fill_rate_pct"] == 100.0

    unknown = demand.assign(zone_id="Mars")
    with pytest.raises(ValueError):
        analyze_supply_demand(unknown, drivers)
    with pytest.raises(ValueError):
        simulate(unknown, drivers, None, proactive=False)

    unknown_driver = make_drivers(["Mars"])
    with pytest.raises(ValueError):
        analyze_supply_demand(demand, unknown_driver)
    with pytest.raises(ValueError):
        simulate(demand, unknown_driver, None, proactive=False)


def test_invalid_full_driver_schemas_are_rejected_by_both_apis() -> None:
    valid = make_drivers(["A"])
    demand = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00"],
        "zone_id": ["A"],
        "predicted_demand": [1],
    })
    distances = make_distances(["A"])
    cases: list[pd.DataFrame] = [
        valid.drop(columns=["driver_id"]),
        valid.drop(columns=["vehicle_type"]),
        valid.assign(status="resting"),
        valid.assign(vehicle_type="diesel"),
        valid.assign(driver_id=None),
        valid.assign(current_zone=None),
        valid.assign(cost_per_km=-1.0),
        valid.assign(cost_per_km=float("nan")),
        valid.assign(cost_per_km=float("inf")),
        valid.assign(cost_per_km=True),
        valid.assign(willingness_score=-0.1),
        valid.assign(willingness_score=1.1),
        valid.assign(willingness_score=float("nan")),
        valid.assign(willingness_score=False),
        valid.assign(max_reloc_km=-1.0),
        valid.assign(max_reloc_km=float("inf")),
        valid.assign(max_reloc_km=True),
    ]
    duplicate = pd.concat([valid, valid], ignore_index=True)
    cases.append(duplicate)
    for bad_drivers in cases:
        with pytest.raises(ValueError):
            analyze_supply_demand(demand, bad_drivers, distances_df=distances)
        with pytest.raises(ValueError):
            simulate(demand, bad_drivers, distances, proactive=False)


def test_invalid_distance_matrices_are_rejected_by_both_apis() -> None:
    drivers = make_drivers(["A"])
    demand = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00"],
        "zone_id": ["A"],
        "predicted_demand": [1],
    })
    cases = [
        pd.DataFrame([[0.0, 1.0]], index=["A", "B"], columns=["A", "B"]),
        pd.DataFrame([[0.0, 0.0], [0.0, 0.0]], index=["A", "A"], columns=["A", "A"]),
        pd.DataFrame([[0.0, 1.0], [1.0, 0.0]], index=["A", "B"], columns=["A", "C"]),
        pd.DataFrame([[0.0, -1.0], [-1.0, 0.0]], index=["A", "B"], columns=["A", "B"]),
        pd.DataFrame([[0.0, float("nan")], [float("nan"), 0.0]], index=["A", "B"], columns=["A", "B"]),
        pd.DataFrame([[0.0, float("inf")], [float("inf"), 0.0]], index=["A", "B"], columns=["A", "B"]),
        pd.DataFrame([[0.0, 2.0], [1.0, 0.0]], index=["A", "B"], columns=["A", "B"]),
        pd.DataFrame([[0.1, 2.0], [2.0, 0.0]], index=["A", "B"], columns=["A", "B"]),
        pd.DataFrame([[False, True], [True, False]], index=["A", "B"], columns=["A", "B"]),
        make_distances(["B"]),
    ]
    for bad_distances in cases:
        with pytest.raises(ValueError):
            analyze_supply_demand(demand, drivers, distances_df=bad_distances)
        with pytest.raises(ValueError):
            simulate(demand, drivers, bad_distances, proactive=False)
    with pytest.raises(ValueError):
        analyze_supply_demand(demand, make_drivers(["B"]), distances_df=make_distances(["A"]))
    with pytest.raises(ValueError):
        simulate(demand, make_drivers(["B"]), make_distances(["A"]), proactive=False)


def test_planner_builds_feasible_global_cost_sorted_edges_and_ignores_ineligible_drivers() -> None:
    from src.simulation import plan_relocations

    state = make_drivers(
        ["A", "A", "A", "B", "B"],
        ["idle", "idle", "busy", "idle", "idle"],
        cost_per_km=[2.0, 2.0, 2.0, 10.0, 10.0],
        willingness_score=[1.0, 0.49, 1.0, 1.0, 0.5],
        max_reloc_km=[10.0, 10.0, 10.0, 5.0, 0.5],
    )
    zones = ["A", "B", "C", "D"]
    distances = make_distances(
        zones,
        [
            [0.0, 5.0, 2.0, 10.0],
            [5.0, 0.0, 1.0, 5.0],
            [2.0, 1.0, 0.0, 4.0],
            [10.0, 5.0, 4.0, 0.0],
        ],
    )
    plan = plan_relocations(state, {"A": 0, "B": 0, "C": 2, "D": 1}, distances)
    assert [(m.driver_id, m.origin, m.destination) for m in plan.moves] == [
        ("D1", "A", "C"),
        ("D4", "B", "C"),
    ]
    assert plan.quotas == {"A": 0, "B": 0, "C": 2, "D": 0}
    assert plan.surpluses["A"] == 2
    assert plan.surpluses["B"] == 2
    assert plan.shortages["C"] == 2
    assert plan.shortages["D"] == 1
    assert all(move.driver_id not in {"D2", "D3", "D5"} for move in plan.moves)
    assert len({move.driver_index for move in plan.moves}) == len(plan.moves)


def test_planner_tie_breaks_same_total_cost_by_lower_cost_per_km() -> None:
    from src.simulation import plan_relocations

    state = make_drivers(
        ["A", "C"],
        cost_per_km=[10.0, 2.0],
        driver_ids=["D_expensive", "D_cheap"],
    )
    distances = make_distances(
        ["A", "B", "C"],
        [[0.0, 1.0, 4.0], [1.0, 0.0, 5.0], [4.0, 5.0, 0.0]],
    )
    plan = plan_relocations(state, {"A": 0, "B": 1, "C": 0}, distances)
    assert [move.driver_id for move in plan.moves] == ["D_cheap"]


def test_gap_and_proactive_evaluation_share_the_same_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.simulation as simulation_module

    drivers = make_drivers(["A", "A", "B"])
    distances = make_distances(
        ["A", "B", "C"],
        [[0.0, 5.0, 10.0], [5.0, 0.0, 5.0], [10.0, 5.0, 0.0]],
    )
    demand = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00", "2026-01-01 00:00"],
        "zone_id": ["A", "B"],
        "predicted_demand": [1, 3],
    })
    calls = []
    original = simulation_module.plan_relocations

    def spy(state, needs, distances=None):
        plan = original(state, needs, distances)
        calls.append(plan)
        return plan

    monkeypatch.setattr(simulation_module, "plan_relocations", spy)
    gaps = analyze_supply_demand(demand, drivers, distances_df=distances)
    gap_plan = calls[-1]
    assert gaps.loc[gaps["zone_id"] == "B", "target_quota"].item() == gap_plan.quotas["B"]
    assert gap_plan.quotas["B"] == 1
    calls_before_eval = len(calls)
    metrics = simulate(demand, drivers, distances, proactive=True)
    assert len(calls) == calls_before_eval + 1
    eval_plan = calls[-1]
    assert [
        (move.driver_id, move.origin, move.destination) for move in eval_plan.moves
    ] == [
        (move.driver_id, move.origin, move.destination) for move in gap_plan.moves
    ]
    assert metrics["moves"] == len(eval_plan.moves)
    assert metrics["dead_mileage_km"] == eval_plan.total_distance_km
    assert metrics["repositioning_cost_inr"] == eval_plan.total_cost_inr


def test_proactive_selects_move_by_total_distance_cost() -> None:
    drivers = make_drivers(["A", "C"], cost_per_km=[2.0, 9.0])
    distances = make_distances(
        ["A", "B", "C"],
        [[0.0, 10.0, 5.0], [10.0, 0.0, 1.0], [5.0, 1.0, 0.0]],
    )
    demand = pd.DataFrame({
        "timestamp": ["2026-01-01 00:00"],
        "zone_id": ["B"],
        "predicted_demand": [1],
    })
    result = simulate(demand, drivers, distances, proactive=True)
    assert result["moves"] == 1
    assert result["dead_mileage_km"] == 1.0
    assert result["repositioning_cost_inr"] == 9.0
    assert result["request_fill_rate_pct"] == 100.0


def test_checked_in_1845_plan_respects_per_origin_and_global_feasibility() -> None:
    from src.simulation import run_simulation
    from src.validation import validate_inputs

    repo_data = Path(__file__).resolve().parents[1] / "data"
    demand = pd.read_csv(repo_data / "mock_demand.csv", parse_dates=["timestamp"])
    drivers = pd.read_csv(repo_data / "drivers.csv")
    distances = pd.read_csv(repo_data / "zone_distances.csv", index_col="zone_id")
    demand, drivers, distances = validate_inputs(demand, drivers, distances)
    result = run_simulation(
        demand, drivers, distances, proactive=True, collect_gaps=True
    )
    assert result.gaps is not None
    timestamp = pd.Timestamp("2026-01-15 18:45:00")
    rows = result.gaps[result.gaps["timestamp"] == timestamp]
    assert len(rows) == 6
    assert result.plans is not None
    plan = result.plans[timestamp]
    assert len(plan.moves) == int(rows["target_quota"].sum())
    assert len(plan.moves) == len({move.driver_index for move in plan.moves})
    assert all(move.willingness_score >= 0.5 for move in plan.moves)
    outgoing: dict[object, int] = {}
    incoming: dict[object, int] = {}
    for move in plan.moves:
        outgoing[move.origin] = outgoing.get(move.origin, 0) + 1
        incoming[move.destination] = incoming.get(move.destination, 0) + 1
        assert move.distance_km <= float(
            drivers.iloc[move.driver_index]["max_reloc_km"]
        )
        assert move.distance_km == pytest.approx(
            float(distances.loc[move.origin, move.destination])
        )
    for origin, count in outgoing.items():
        assert count <= plan.surpluses[origin]
    for destination, count in incoming.items():
        assert count <= plan.shortages[destination]
        assert count == int(rows.loc[rows["zone_id"] == destination, "target_quota"].item())
    assert sum(plan.quotas.values()) == len(plan.moves)
    assert sum(plan.quotas.values()) <= sum(plan.surpluses.values())
    assert sum(plan.quotas.values()) <= sum(plan.shortages.values())


def test_demo_partial_missing_inputs_generated_without_overwriting_forecast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "data"
    generate_data(data, 42)
    forecast_path = data / "mock_demand.csv"
    custom = pd.DataFrame({
        "timestamp": ["2026-01-15 00:00"],
        "zone_id": ["Majestic"],
        "predicted_demand": [7],
    })
    custom.to_csv(forecast_path, index=False)
    forecast_before = forecast_path.read_bytes()
    zones_before = (data / "zones.csv").read_bytes()
    (data / "drivers.csv").unlink()
    (data / "zone_distances.csv").unlink()
    fresh = tmp_path / "fresh"
    generate_data(fresh, 42)
    import run_demo

    monkeypatch.setattr(run_demo, "DATA_DIR", data)
    run_demo.main([])
    assert forecast_path.read_bytes() == forecast_before
    assert (data / "zones.csv").read_bytes() == zones_before
    assert (data / "drivers.csv").read_bytes() == (fresh / "drivers.csv").read_bytes()
    assert (data / "zone_distances.csv").read_bytes() == (
        fresh / "zone_distances.csv"
    ).read_bytes()
    gaps = pd.read_csv(data / "supply_demand_gaps.csv")
    assert len(gaps) == 1
    assert gaps.loc[0, "predicted_demand"] == 7


def test_demo_external_demand_path_is_read_only_and_used_for_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "data"
    external = tmp_path / "external_forecast.csv"
    custom = pd.DataFrame({
        "timestamp": ["2026-01-15 00:00", "2026-01-15 00:15"],
        "zone_id": ["Majestic", "MG Road"],
        "predicted_demand": [7, 3],
    })
    custom.to_csv(external, index=False)
    external_before = external.read_bytes()
    import run_demo

    monkeypatch.setattr(run_demo, "DATA_DIR", data)
    run_demo.main(["--demand-path", str(external)])
    assert external.read_bytes() == external_before
    assert (data / "zones.csv").is_file()
    assert (data / "drivers.csv").is_file()
    assert (data / "zone_distances.csv").is_file()
    assert not (data / "mock_demand.csv").exists()
    gaps = pd.read_csv(data / "supply_demand_gaps.csv")
    assert len(gaps) == 2
    assert list(gaps["predicted_demand"]) == [7, 3]
    metrics = pd.read_csv(data / "metrics_comparison.csv")
    assert len(metrics) == 2
