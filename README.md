# RideWise — Member 3 simulation module

Synthetic-data MVP for driver simulation and supply-demand analysis. No live ride-platform API or trained ML model is used. Run from the project root in Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe run_demo.py
```

`run_demo.py` writes all 576 gap-analysis rows (96 intervals × 6 zones) to `data/supply_demand_gaps.csv` and prints a console preview of the first two intervals (12 rows) alongside the Reactive vs Proactive comparison.

## CSV contracts

- `zones.csv`: `zone_id,latitude,longitude` (six named Bengaluru zones).
- `zone_distances.csv`: first column `zone_id`; remaining columns are the same zone IDs, with symmetric road-distance estimates in km and zero diagonal.
- `drivers.csv`: `driver_id,current_zone,status,vehicle_type,cost_per_km,willingness_score,max_reloc_km`. Status is `idle|busy`; vehicle is `fuel|ev`; `cost_per_km` is in INR/km based on approximate Bengaluru operating cost assumptions (`ev`: ₹4.00–₹7.00/km; `fuel`: ₹8.00–₹13.00/km).
- `mock_demand.csv` and teammate forecast input: exactly `timestamp,zone_id,predicted_demand`; one row per zone and 15-minute interval (576 rows for a 24-hour day). Demand is a non-negative request count.
- `supply_demand_gaps.csv`: 576 rows (96 intervals × 6 zones) with columns `timestamp,zone_id,predicted_demand,available_supply,gap,zone_status,target_quota`. Positive `gap` is `SURPLUS`, negative is `SHORTAGE`, zero is `BALANCED`; `target_quota` is capped by idle supply elsewhere. Each interval is compared against the static initial idle driver snapshot from `drivers.csv`.
- `metrics_comparison.csv`: `strategy,driver_utilisation_pct,request_fill_rate_pct,avg_wait_min,unserved_requests,dead_mileage_km,repositioning_cost_inr,moves`.

## Evaluation formulas

- `driver_utilisation_pct = 100 × busy_driver_slots / total_driver_slots`
- `request_fill_rate_pct = 100 × served_requests / total_requests`
- `avg_wait_min`: mean wait across all requests, where each served request waits `min(30.0, 4.0 + (reloc_km / 20.0) × 60.0)` minutes (4.0 min base same-zone pickup + cross-zone travel at 20 km/h, capped at 30.0 min; local idle drivers are assigned first so `reloc_km = 0`) and each unserved request incurs a `15.0`-minute interval penalty.
- `repositioning_cost_inr = sum(distance_km × cost_per_km)` across proactive moves.

## Plug in an ML forecast

Export forecast rows using the three-column input schema (`timestamp,zone_id,predicted_demand`), replace `data/mock_demand.csv` (or pass an equivalent DataFrame to `analyze_supply_demand`), and retain zone IDs matching `zones.csv`. `analyze_supply_demand(forecast_df, drivers_df, horizon_slots=None)` is model-agnostic and returns all intervals by default (pass an integer `horizon_slots >= 1` to restrict to the first `N` 15-minute slots).

Seed 42 makes synthetic generation reproducible. No strategy improvements are hardcoded; all reported metrics derive directly from the simulation inputs and rules. See `VIVA_NOTES.md` for full formulas and limitations.
