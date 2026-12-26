# Viva notes: formulas and assumptions

## Data generation

The six zones use approximate Bengaluru coordinates. Great-circle distance uses the Haversine formula `a = sin²(Δφ/2) + cos(φ1)cos(φ2)sin²(Δλ/2)` and `d = 2R asin(√a)` with `R = 6,371 km`; road distance is `1.3 × d` rounded to one decimal and stored symmetrically with zero diagonal. Seed `42` from `src/constants.py` drives synthetic driver zone, status (`idle`/`busy`), vehicle (`fuel`/`ev`), willingness, relocation limit (`5–25 km`), `cost_per_km`, and Poisson demand. `generate_data(output_dir, seed, only_missing=False)` can write all default CSVs or only absent ones, preserving existing files.

Demand is a Poisson sample around zone profiles and Gaussian morning/evening commute peaks across 96 fifteen-minute intervals (576 rows). It is mock demand, not observed platform data.

### Bengaluru operating cost note (`cost_per_km`)

Generated values are synthetic blended assumptions, not measured costs or direct tariff conversions:

- **EV (`ev`)**: ₹4.00–₹7.00/km — blended energy/charging, maintenance, battery/vehicle depreciation, and public-charging allowance.
- **Fuel (`fuel`)**: ₹8.00–₹13.00/km — blended petrol/diesel consumption in Bengaluru traffic, maintenance, and depreciation.

Sources (December 2026 assumption note):

- Petrol price snapshot ₹111.68/L dated 26-Dec-2026, The Hindu BusinessLine: <https://www.thehindubusinessline.com/fuel-prices/petrol-price-today/karnataka/bangalore/>.
- KERC official tariff order, LT-6(c) EV charging ₹4.50/kWh for FY25-26 through FY27-28: <https://kerc.karnataka.gov.in/uploads/96731743148968.pdf> and <https://kerc.karnataka.gov.in/143/tariff-order-2025/en>.
- Public AC ₹10–18/kWh and DC ₹18–30+/kWh are indicative operator rates, not BESCOM tariffs: <https://www.mymotor.in/blog/ev-charging-cost-india-state-wise-tariff> and Bengaluru listings <https://chargedekho.in/prices/bengaluru/>.

## Validation and ceiling policy

`src/validation.py` is shared by both APIs. Demand requires valid timestamps, unique `(timestamp, zone_id)`, finite non-negative numeric demand without booleans, and known zone IDs. Values within `1e-9` of an integer are snapped to that integer; all other fractional forecasts are ceiling-normalized (e.g. `3.9 -> 4`, `0.2 -> 1`). Both gap CSV output and simulation consume these integers. Without a distance matrix, known zones come from `data/zones.csv` (or the canonical constant); a complete valid distance matrix defines the zone universe and permits custom fixture zone IDs. Drivers require the full canonical schema, unique non-null IDs, valid `idle|busy` and `fuel|ev` enums, finite numeric fields, and bounds `cost_per_km >= 0`, `0 <= willingness_score <= 1`, `max_reloc_km >= 0`. Distance matrices must be square with matching unique labels, finite/non-negative values, symmetric entries, zero diagonal, and coverage of all demand/driver zones.

Empty schema-valid demand returns zero rows with exact `GAP_COLUMNS` and fixed dtypes: `timestamp` datetime64[ns], `predicted_demand`/`available_supply`/`gap`/`target_quota` int64, and object/string zone/status labels.

## Supply-demand calculation (576-row schema)

`src/gap_analysis.py` produces all `96 × 6 = 576` rows in `data/supply_demand_gaps.csv` with columns:

`timestamp,zone_id,predicted_demand,available_supply,gap,zone_status,target_quota`

For each `(timestamp, zone_id)` row:

- `available_supply`: rolling idle-driver count in that zone at the start of the interval, after releasing drivers whose `busy_until <= slot` and before applying the interval's planned moves. Initially busy drivers are unavailable in slot 0 and release at slot 1.
- `gap = available_supply - normalized_predicted_demand`: negative is `SHORTAGE`, positive is `SURPLUS`, zero is `BALANCED`.
- `target_quota`: the number of concrete moves into that zone in the shared relocation plan for the interval. Both gap analysis and proactive evaluation call `src/simulation.py`; the plan and rolling relocation/serve/busy transitions are identical.

`run_demo.py` preserves existing input CSVs by default and generates only absent ones individually, supports `--regenerate` for fresh seed-42 defaults, and supports `--demand-path PATH` to read an external forecast without modifying it. It prints the first two forecast intervals and persists all rows and metrics.

## Shared rolling engine and relocation planner

`src/simulation.py` owns the rolling state machine and planner. At each slot it releases drivers with `busy_until <= slot`, snapshots idle supply, computes `needs` from normalized integer demand, plans proactive moves (also when collecting gap rows), applies the concrete plan, then serves requests zone by zone.

Planner rules:

- Candidate edges use idle drivers with `willingness_score >= 0.5`, origin surplus `max(0, idle_count(origin) - ceil(demand(origin)))`, target shortage `max(0, ceil(demand(dest)) - idle_count(dest))`, and distance `<= max_reloc_km`.
- Edges are sorted globally by `(distance * cost_per_km, cost_per_km, -willingness_score, driver_id, natural origin, natural destination)`.
- Matching consumes each driver at most once; outgoing moves from an origin cannot exceed its surplus; incoming quota to a destination cannot exceed its shortage. Therefore per-target quotas sum to the selected feasible matching and never exceed the eligible candidate pool.
- Reactive makes no pre-moves and serves only idle drivers already in the requested zone; proactive applies the plan first and then serves from each zone. Drivers assigned a ride remain busy for `max(1, ceil(pickup_wait / 15))` intervals (no blanket interval-end reset).

## Evaluation formulas

- **Dead mileage**: `dead_mileage_km = Σ distance_km` over proactive moves.
- **Repositioning cost**: `repositioning_cost_inr = Σ (distance_km × cost_per_km)` over proactive moves.
- **Driver utilisation** (`driver_utilisation_pct`): `100 × busy_driver_slots / total_driver_slots`, counting initially busy drivers, ongoing rides, and drivers serving during each interval, divided by `drivers × intervals`.
- **Request fill rate** (`request_fill_rate_pct`): `100 × served_requests / total_requests` (0 if no requests).
- **Average wait** (`avg_wait_min`): a served request waits `min(30.0, 4.0 + (pickup_distance_km / 20.0) × 60.0)` minutes. Both same-zone and pre-positioned service have `pickup_distance_km = 0`, so served wait is exactly `4.0` minutes; relocation distance is dead mileage/cost only and is not charged again as pickup wait. Each unserved request adds `15.0` minutes; `avg_wait_min = total_wait_min / total_requests` (0 if no requests).

Reactive has zero moves, dead mileage, and repositioning cost. Proactive may raise dead mileage/cost while reducing unserved requests; every difference comes from inputs and these rules, not hardcoded improvements.
