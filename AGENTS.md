# RideWise project context

- Project: RideWise — AI-Powered Demand Forecasting and Smart Driver Repositioning; synthetic-data MVP, no live platform APIs.
- Course: BIS586, Dept. of ISE, Acharya Institute of Technology; guided by Dr. Pankaj Kumar.
- Member 3: driver simulation and supply-demand analysis in Python and Pandas.
- MVP: six urban zones; 15-minute intervals, 30–60-minute horizon; per-zone `target_quota` to limit hotspot crowding. Account for location, `idle`/`busy` availability, `fuel`/`ev`, INR/km repositioning cost, willingness, and max relocation distance.
- Evaluate utilisation, passenger wait, unserved requests, repositioning distance/dead mileage, and cost.
- Keep modules decoupled through documented CSV schemas so teammate ML forecasts can be substituted.
- Environment: native Windows PowerShell and `.venv` only; do not use WSL2.
- Reproducibility: random seed 42.
