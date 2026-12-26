"""Run RideWise data generation, gap analysis, and metrics comparison."""
from pathlib import Path
import pandas as pd
from src.generate_data import generate_data
from src.gap_analysis import save_gap_analysis
from src.evaluate_metrics import evaluate


def main() -> None:
    """Execute the synthetic demonstration from the repository root."""
    root = Path(__file__).resolve().parent
    data = root / "data"
    generate_data(data, seed=42)
    demand = pd.read_csv(data / "mock_demand.csv", parse_dates=["timestamp"])
    drivers = pd.read_csv(data / "drivers.csv")
    gaps = save_gap_analysis(demand, drivers, data / "supply_demand_gaps.csv")
    metrics = evaluate(data, data / "metrics_comparison.csv")
    preview_timestamps = sorted(gaps["timestamp"].unique())[:2]
    preview = gaps[gaps["timestamp"].isin(preview_timestamps)]
    print("Supply-demand snapshot (first two forecast intervals):")
    print(preview.to_string(index=False))
    print(f"\nSaved {len(gaps)} gap rows to {data / 'supply_demand_gaps.csv'}")
    print("\nReactive vs Proactive:")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
