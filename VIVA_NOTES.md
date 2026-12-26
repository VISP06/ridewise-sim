# Viva notes: formulas and assumptions

## Data generation

The six zones use approximate Bengaluru coordinates. Great-circle distance uses the Haversine formula: `a = sin²(Δφ/2) + cos(φ1)cos(φ2)sin²(Δλ/2)` and `d = 2R asin(√a)`, with Earth radius `R = 6,371 km`. The road-distance approximation is `1.3 × d`, rounded to one decimal place. Symmetry follows because the distance between a pair is stored once in both directions; diagonal entries are zero.

The random number generator is initialized with seed 42. Driver zone, status (`idle`/`busy`), vehicle type (`fuel`/`ev`), willingness score, relocation limit (`5–25 km`), and `cost_per_km` are synthetic.

### Bengaluru operating cost note (`cost_per_km`)

Repositioning cost rates are synthetic MVP assumptions chosen to reflect approximate Bengaluru variable operating costs per km rather than metered customer fares:

- **EV (`ev`)**: `₹4.00–₹7.00/km` (charging electricity and routine battery/vehicle maintenance amortisation; lower variable running cost per km).
- **Fuel (`fuel`)**: `₹8.00–₹13.00/km` (petrol/diesel consumption in Bengaluru stop-and-go urban traffic plus routine maintenance).

Demand is a Poisson sample around zone-specific profiles multiplied by smooth morning and evening Gaussian commute peaks across 96 fifteen-minute intervals (576 rows total). It is mock demand, not observed platform data.

## Supply-demand calculation (576-row schema)

`src/gap_analysis.py` produces all `96 × 6 = 576` rows in `data/supply_demand_gaps.csv` with schema:

`timestamp,zone_id,predicted_demand,available_supply,gap,zone_status,target_quota`

For each `(timestamp, zone_id)` row:

- `available_supply`: count of drivers with status `idle` in that zone (static initial snapshot from `drivers.csv`; dynamic fleet movement is tracked inside `src/evaluate_metrics.py`).
- `gap = available_supply - predicted_demand`: negative means `SHORTAGE`, positive means `SURPLUS`, zero means `BALANCED`.
- `target_quota = min(ceil(max(0, -gap)), idle_drivers_elsewhere)`. This cap prevents impossible requests for supply; the quota is an upper bound for moves into that zone, not a crowding invitation.

`run_demo.py` prints only the first two forecast intervals (12 rows) as a concise console preview while persisting all 576 rows to CSV.

## Evaluation formulas and limitations

Reactive makes no pre-moves. Proactive sorts eligible idle surplus drivers (`willingness_score >= 0.5`, then lower `cost_per_km`) and greedily sends each to the nearest shortage within that driver's `max_reloc_km`, while honoring zone shortages and not exhausting the origin's surplus.

- **Dead mileage**: `dead_mileage_km = Σ distance_km` across all one-way proactive moves.
- **Repositioning cost**: `repositioning_cost_inr = Σ (distance_km × cost_per_km)` across all proactive moves.
- **Driver utilisation** (`driver_utilisation_pct`): `100 × busy_driver_slots / total_driver_slots`, counting drivers busy during each 15-minute interval (including drivers already `busy` at interval 0 and drivers assigned to rides in that interval) divided by `drivers × intervals`.
- **Request fill rate** (`request_fill_rate_pct`): `100 × served_requests / total_requests` (kept separate from driver utilisation so service coverage and fleet busy time are not conflated).
- **Average wait time** (`avg_wait_min`):
  - Local idle drivers (`reloc_km = 0`) are assigned before repositioned drivers within a zone.
  - Each served request waits `min(MAX_WAIT_CAP_MIN, BASE_PICKUP_WAIT_MIN + (reloc_km / AVG_SPEED_KMH) × 60)` minutes, with:
    - `BASE_PICKUP_WAIT_MIN = 4.0` min (midpoint of a 3–5 min same-zone pickup baseline),
    - `AVG_SPEED_KMH = 20.0` km/h (approximate urban average speed for cross-zone travel),
    - `MAX_WAIT_CAP_MIN = 30.0` min (cap to prevent extreme outlier reposition distances from skewing the mean).
  - Each unserved request incurs `UNSERVED_WAIT_PENALTY_MIN = 15.0` min (one simulation interval penalty).
  - `avg_wait_min = total_wait_min / total_requests` (0.0 if `total_requests == 0`).

Each 15-minute interval assigns up to one idle driver to each request in a zone and releases busy drivers at interval end. Proactive may increase dead mileage and repositioning cost, and repositioning a driver across zones can add pickup travel time for that ride. No improvements are hardcoded; every difference between Reactive and Proactive comes strictly from the inputs and simulation rules and should be discussed as a trade-off, not proof of production impact.
