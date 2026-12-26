"""Phase 3 tests for scenarios, horizon sweep, and chart generation."""
from __future__ import annotations

from pathlib import Path
import struct
import numpy as np
import pandas as pd
import pytest

from src.constants import DATA_DIR, SEED
from src.horizon_sweep import HORIZON_COLUMNS, HORIZON_SLOTS, run_horizon_sweep
from src.plot_results import CHART_FILENAMES, main as plot_results_main, plot_results
from src.scenarios import (
    EV_ONLY_COST_PER_KM,
    SCENARIO_COLUMNS,
    SCENARIO_NAMES,
    run_scenarios,
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def test_scenario_csv_schema_and_four_scenarios(tmp_path: Path) -> None:
    """Scenario output matches schema and covers all four scenarios."""
    output_path = tmp_path / "scenario_results.csv"
    run_scenarios(DATA_DIR, output_path)
    df = pd.read_csv(output_path)

    assert list(df.columns) == SCENARIO_COLUMNS
    assert len(SCENARIO_NAMES) == 4
    assert len(df) == 8
    assert set(df["scenario"]) == set(SCENARIO_NAMES)
    for scenario, group in df.groupby("scenario"):
        assert set(group["strategy"]) == {"Reactive", "Proactive"}, scenario
    assert not df.isna().any().any()


def test_scenario_output_is_deterministic(tmp_path: Path) -> None:
    """Repeated seed-42 scenario runs produce identical CSV output."""
    first_path = tmp_path / "first.csv"
    second_path = tmp_path / "second.csv"

    first = run_scenarios(DATA_DIR, first_path, seed=SEED)
    second = run_scenarios(DATA_DIR, second_path, seed=SEED)

    pd.testing.assert_frame_equal(first, second)
    assert first_path.read_text(encoding="utf-8") == second_path.read_text(
        encoding="utf-8"
    )
    with pytest.raises(ValueError, match="seed"):
        run_scenarios(DATA_DIR, tmp_path / "bad.csv", seed=SEED + 1)


def test_ev_only_proactive_cost_below_mixed(tmp_path: Path) -> None:
    """EV-only proactive repositioning costs less than the mixed fleet.

    Fixed assumption: ``ev_only_fleet`` keeps seed-42 demand, driver zones,
    initial statuses, willingness scores, and max relocation distances fixed,
    and sets every driver to ``vehicle_type='ev'`` with the synthetic midpoint
    blended rate ``EV_ONLY_COST_PER_KM`` (INR 5.50/km, midpoint of INR
    4.00-7.00/km). Because the seed-42 mixed fleet (~70% fuel at INR
    8.00-13.00/km, ~30% EV at INR 4.00-7.00/km) has a higher mean INR/km,
    total proactive repositioning cost is strictly lower under the fixed
    EV-only assumption.
    """
    drivers = pd.read_csv(DATA_DIR / "drivers.csv")
    assert float(drivers["cost_per_km"].mean()) > EV_ONLY_COST_PER_KM

    output_path = tmp_path / "scenario_results.csv"
    df = run_scenarios(DATA_DIR, output_path)
    proactive = df.loc[df["strategy"] == "Proactive"].set_index("scenario")
    mixed_cost = float(proactive.loc["normal_day", "repositioning_cost_inr"])
    ev_cost = float(proactive.loc["ev_only_fleet", "repositioning_cost_inr"])

    assert ev_cost < mixed_cost


def test_horizon_sweep_three_rows_and_required_columns(tmp_path: Path) -> None:
    """Horizon sweep emits three rows (30/45/60 min) with required columns."""
    output_path = tmp_path / "horizon_sweep.csv"
    run_horizon_sweep(DATA_DIR, output_path)
    df = pd.read_csv(output_path)

    assert len(df) == 3
    assert list(df.columns) == HORIZON_COLUMNS
    assert list(df["lookahead_slots"]) == list(HORIZON_SLOTS)
    assert list(df["horizon_minutes"]) == [30, 45, 60]
    assert set(df["strategy"]) == {"Proactive"}

    numeric_columns = [
        "unserved_requests",
        "dead_mileage_km",
        "repositioning_cost_inr",
        "reactive_unserved_requests",
        "saved_rides_vs_reactive",
        "cost_per_saved_ride_inr",
        "cost_per_saved_ride",
    ]
    for column in numeric_columns:
        values = pd.to_numeric(df[column], errors="raise").to_numpy(dtype=float)
        assert np.isfinite(values).all(), column
    assert (df["unserved_requests"] >= 0).all()
    assert (df["dead_mileage_km"] >= 0).all()
    assert (df["repositioning_cost_inr"] >= 0).all()


def _assert_valid_png(path: Path) -> None:
    assert path.is_file(), f"missing chart: {path}"
    content = path.read_bytes()
    assert len(content) > 24, f"empty or truncated chart: {path}"
    assert content.startswith(PNG_SIGNATURE), f"not a valid PNG: {path}"
    assert content[12:16] == b"IHDR", f"missing IHDR chunk: {path}"
    width, height = struct.unpack(">II", content[16:24])
    assert width > 0 and height > 0, f"invalid PNG dimensions: {width}x{height}"


def _write_minimal_chart_inputs(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"timestamp": "2026-01-15 00:00:00", "zone_id": "Majestic", "gap": 0},
            {"timestamp": "2026-01-15 01:00:00", "zone_id": "Koramangala", "gap": 4},
        ]
    ).to_csv(data_dir / "supply_demand_gaps.csv", index=False)
    pd.DataFrame(
        [
            {
                "strategy": "Reactive",
                "request_fill_rate_pct": 90.0,
                "driver_utilisation_pct": 45.0,
                "avg_wait_min": 5.0,
                "unserved_requests": 10,
                "dead_mileage_km": 0.0,
            },
            {
                "strategy": "Proactive",
                "request_fill_rate_pct": 98.0,
                "driver_utilisation_pct": 48.0,
                "avg_wait_min": 4.2,
                "unserved_requests": 2,
                "dead_mileage_km": 12.5,
            },
        ]
    ).to_csv(data_dir / "metrics_comparison.csv", index=False)
    pd.DataFrame(
        [
            {
                "scenario": "normal_day",
                "strategy": "Reactive",
                "unserved_requests": 10,
                "repositioning_cost_inr": 0.0,
            },
            {
                "scenario": "normal_day",
                "strategy": "Proactive",
                "unserved_requests": 2,
                "repositioning_cost_inr": 100.0,
            },
            {
                "scenario": "custom_case",
                "strategy": "Reactive",
                "unserved_requests": 12,
                "repositioning_cost_inr": 0.0,
            },
            {
                "scenario": "custom_case",
                "strategy": "Proactive",
                "unserved_requests": 4,
                "repositioning_cost_inr": 80.0,
            },
        ]
    ).to_csv(data_dir / "scenario_results.csv", index=False)
    pd.DataFrame(
        [
            {
                "lookahead_slots": 2,
                "horizon_minutes": 30,
                "unserved_requests": 5,
                "dead_mileage_km": 10.0,
                "repositioning_cost_inr": 50.0,
            },
            {
                "lookahead_slots": 4,
                "horizon_minutes": 60,
                "unserved_requests": 5,
                "dead_mileage_km": 10.0,
                "repositioning_cost_inr": 50.0,
            },
        ]
    ).to_csv(data_dir / "horizon_sweep.csv", index=False)


def test_plot_results_creates_four_non_empty_pngs(tmp_path: Path) -> None:
    """plot_results writes all four valid PNG charts without mutating data."""
    input_files = (
        "supply_demand_gaps.csv",
        "metrics_comparison.csv",
        "scenario_results.csv",
        "horizon_sweep.csv",
    )
    before = {name: (DATA_DIR / name).read_bytes() for name in input_files}
    output_dir = tmp_path / "charts"
    generated = plot_results(DATA_DIR, output_dir)
    expected = [output_dir / name for name in CHART_FILENAMES]

    assert generated == expected
    for path in expected:
        _assert_valid_png(path)
    after = {name: (DATA_DIR / name).read_bytes() for name in input_files}
    assert after == before


def test_plot_results_cli_writes_charts(tmp_path: Path) -> None:
    """CLI entrypoint writes all four valid PNG charts to --output-dir."""
    output_dir = tmp_path / "cli_charts"
    plot_results_main(["--data-dir", str(DATA_DIR), "--output-dir", str(output_dir)])
    for name in CHART_FILENAMES:
        _assert_valid_png(output_dir / name)


def test_plot_results_handles_partial_and_uniform_inputs(tmp_path: Path) -> None:
    """Charts render cleanly for partial hours, non-negative gaps, and flat sweeps."""
    custom_dir = tmp_path / "custom_data"
    output_dir = tmp_path / "custom_charts"
    _write_minimal_chart_inputs(custom_dir)

    generated = plot_results(custom_dir, output_dir)
    expected = [output_dir / name for name in CHART_FILENAMES]
    assert generated == expected
    for path in expected:
        _assert_valid_png(path)


def test_plot_results_validates_missing_and_invalid_inputs(tmp_path: Path) -> None:
    """Missing files, missing columns, nulls, empty CSVs, and non-finite values fail fast."""
    missing_dir = tmp_path / "missing"
    missing_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="supply_demand_gaps.csv"):
        plot_results(missing_dir, tmp_path / "out_missing")

    bad_dir = tmp_path / "bad_data"
    out_dir = tmp_path / "out_bad"
    _write_minimal_chart_inputs(bad_dir)

    pd.DataFrame([{"zone_id": "Majestic", "gap": 1}]).to_csv(
        bad_dir / "supply_demand_gaps.csv", index=False
    )
    with pytest.raises(ValueError, match="missing required columns"):
        plot_results(bad_dir, out_dir)

    pd.DataFrame(
        [{"timestamp": "not-a-date", "zone_id": "Majestic", "gap": 1}]
    ).to_csv(bad_dir / "supply_demand_gaps.csv", index=False)
    with pytest.raises(ValueError, match="valid datetimes"):
        plot_results(bad_dir, out_dir)

    pd.DataFrame(
        [{"timestamp": "2026-01-15 00:00:00", "zone_id": None, "gap": 1}]
    ).to_csv(bad_dir / "supply_demand_gaps.csv", index=False)
    with pytest.raises(ValueError, match="zone_id"):
        plot_results(bad_dir, out_dir)

    _write_minimal_chart_inputs(bad_dir)
    metrics = pd.read_csv(bad_dir / "metrics_comparison.csv")
    metrics.loc[0, "dead_mileage_km"] = float("inf")
    metrics.to_csv(bad_dir / "metrics_comparison.csv", index=False)
    with pytest.raises(ValueError, match="finite numbers"):
        plot_results(bad_dir, out_dir)

    _write_minimal_chart_inputs(bad_dir)
    pd.DataFrame(
        columns=["scenario", "strategy", "unserved_requests", "repositioning_cost_inr"]
    ).to_csv(bad_dir / "scenario_results.csv", index=False)
    with pytest.raises(ValueError, match="at least one row"):
        plot_results(bad_dir, out_dir)
