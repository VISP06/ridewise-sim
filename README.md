# RideWise — Member 3 simulation module

Synthetic-data MVP for driver simulation and supply-demand analysis. No live ride-platform API or trained ML model is used. Run from the project root in Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe run_demo.py
```

Dependencies are pinned in `requirements.txt` (`numpy==2.5.5`, `pandas==3.1.2`, `pytest==9.2.0`).

## Demo CLI

```powershell
.\.venv\Scripts\python.exe run_demo.py [--regenerate] [--demand-path PATH]
```

- By default `run_demo.py` preserves every existing generated input in `data/` and generates only the missing ones individually (`zones.csv`, `drivers.csv`, `zone_distances.csv`, `mock_demand.csv`). A plugged-in forecast therefore survives a normal run.
- `--regenerate` explicitly overwrites generated defaults with fresh seed-42 synthetic inputs.
- `--demand-path PATH` reads an external forecast CSV for both gap analysis and metrics; that file is read-only and is never modified. Missing default inputs other than the demand file are generated if needed.
- The console prints the first two forecast intervals and the Reactive vs Proactive comparison; the full gap CSV and metrics CSV are written to `data/`.

## CSV contracts

- `zones.csv`: `zone_id,latitude,longitude` (six named Bengaluru zones). Without a distance matrix, demand/driver zone IDs must be project zone IDs from this file (falling back to the canonical six-zone constant).
- `zone_distances.csv`: first column `zone_id`; remaining columns are the same unique zone labels. It must be square, finite, non-negative, symmetric with zero diagonal, and cover all demand/driver zones. When a complete matrix is supplied, its labels define the zone universe so custom fixture IDs are allowed.
- `drivers.csv`: complete canonical schema `driver_id,current_zone,status,vehicle_type,cost_per_km,willingness_score,max_reloc_km`. `driver_id` is non-null and unique; status is `idle|busy`; vehicle is `fuel|ev`; numeric fields are finite with `cost_per_km >= 0`, `max_reloc_km >= 0`, and `0 <= willingness_score <= 1`.
- `mock_demand.csv` and teammate forecast input: exactly `timestamp,zone_id,predicted_demand`; valid datetimes and at most one row per `(timestamp, zone_id)`. Demand must be finite and non-negative. Forecasts are ceiling-normalized after snapping values within `1e-9` of an integer, so `3.9 -> 4` and `0.2 -> 1`; fractional values are not preserved. Both gap analysis and simulation consume and report the same normalized integers.
- `supply_demand_gaps.csv`: columns `timestamp,zone_id,predicted_demand,available_supply,gap,zone_status,target_quota`. Positive `gap` is `SURPLUS`, negative is `SHORTAGE`, zero is `BALANCED`. `available_supply` is the rolling idle snapshot after busy releases and before planned moves. `target_quota` is the count of concrete planned driver moves into that shortage, not a static snapshot. Empty schema-valid demand returns a zero-row frame with fixed dtypes (`timestamp datetime64[ns]`, integer demand/supply/gap/quota, object/string zone and status).
- `metrics_comparison.csv`: `strategy,driver_utilisation_pct,request_fill_rate_pct,avg_wait_min,unserved_requests,dead_mileage_km,repositioning_cost_inr,moves`.

Shared contracts live in `src/constants.py`; validation lives in `src/validation.py`; the single rolling engine and relocation planner live in `src/simulation.py` and are called by both `src/gap_analysis.py` and `src/evaluate_metrics.py`.

## Shared rolling engine and relocation planner

At each chronological interval, busy drivers are released only when `busy_until <= slot`. Initially busy drivers are unavailable at slot 0 and release at slot 1. For proactive planning/gap state, the planner builds actual eligible driver-to-shortage edges using idle status, `willingness_score >= 0.5`, `distance <= max_reloc_km`, origin surplus `max(0, idle - ceil(demand))`, and target shortage `max(0, ceil(demand) - idle)`. Edges are sorted globally by `(distance * cost_per_km, cost_per_km, -willingness_score, driver_id, natural origin, natural destination)` and matched greedily so each driver is used at most once and each origin/target respects its surplus/shortage. The concrete plan's move counts are the gap rows' `target_quota`; proactive evaluation applies the same plan. Gap analysis runs the same relocation, service, and busy transitions so its rolling state matches evaluation. When no distance matrix is supplied to gap analysis, eligible surplus drivers are treated as zero-distance reachable; pass the matrix (as the demo does) for real reachability.

Reactive only serves idle drivers already in the requested zone and makes no moves. Proactive first applies the shared plan, then serves requests from idle drivers in each zone. Drivers assigned a ride stay busy for `max(1, ceil(pickup_wait / 15))` intervals and are released only on completion. Same-zone pickup and pre-positioned pickup both have `pickup_distance_km = 0`, so the baseline pickup wait is `4.0` minutes; relocation distance is dead mileage/cost only and is never charged again as passenger wait.

## Evaluation formulas

- `driver_utilisation_pct = 100 × busy_driver_slots / total_driver_slots`, where each interval counts ongoing busy drivers plus drivers serving rides.
- `request_fill_rate_pct = 100 × served_requests / total_requests` (0 when there are no requests).
- `avg_wait_min = total_wait_min / total_requests`: served requests wait `min(30.0, 4.0 + (0 / 20.0) × 60.0) = 4.0` minutes because pickup distance after same-zone/pre-positioned service is zero; each unserved request incurs `15.0` minutes. Average is 0 when there are no requests.
- `dead_mileage_km = Σ distance_km` across proactive moves; `repositioning_cost_inr = Σ distance_km × cost_per_km`.
- All outcomes derive from validated inputs and the shared rules; no strategy improvements are hardcoded.

## Bengaluru cost assumptions and citations

`cost_per_km` in generated drivers is synthetic: `ev` in ₹4.00–₹7.00/km and `fuel` in ₹8.00–₹13.00/km. These are blended assumptions covering energy/fuel, maintenance/depreciation, and public-charging allowances, not measured fleet costs or direct unit conversions from tariffs:

- Petrol reference: ₹111.68/L Bengaluru snapshot dated 26 December 2026, The Hindu BusinessLine: <https://www.thehindubusinessline.com/fuel-prices/petrol-price-today/karnataka/bangalore/>.
- Official KERC LT-6(c) EV charging tariff: ₹4.50/kWh for FY25-26 to FY27-28: <https://kerc.karnataka.gov.in/uploads/96731743148968.pdf> and <https://kerc.karnataka.gov.in/143/tariff-order-2025/en>.
- Public charging listings are indicative operator rates, not BESCOM tariffs: AC roughly ₹10–18/kWh and DC roughly ₹18–30+/kWh, see <https://www.mymotor.in/blog/ev-charging-cost-india-state-wise-tariff> and Bengaluru listings <https://chargedekho.in/prices/bengaluru/>.

## Plug in an ML forecast

Export rows with `timestamp,zone_id,predicted_demand`, either replace `data/mock_demand.csv` or pass `--demand-path PATH` (or pass a DataFrame to `analyze_supply_demand`). Keep zone IDs matching `zones.csv` (or supply a complete distance matrix whose labels define the zones). `run_demo.py` preserves a replaced default forecast unless `--regenerate` is passed, and never modifies an external `--demand-path` file. `analyze_supply_demand(forecast_df, drivers_df, horizon_slots=None, distances_df=None)` returns all intervals by default; pass an integer `horizon_slots >= 1` to restrict to the first `N` 15-minute slots.

Seed 42 makes synthetic generation reproducible. Library default paths resolve to the repository `data/` directory. See `VIVA_NOTES.md` for full formulas and assumptions.
