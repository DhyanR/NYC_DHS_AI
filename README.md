# NYC Shelter Census: Forecasting and Executive Dashboard

A Power BI dashboard and Python forecasting pipeline built on the NYC Department of Homeless Services (DHS) Daily Report, a public dataset of how many people are in DHS shelter each day.

![Predictive Planning page](docs/predictive_planning.png)

## What it does

- **Power BI dashboard** (six pages), connected live to NYC Open Data: census trends, population mix, anomaly detection, forecasting and automated data quality checks.
- **Python pipeline** that downloads the same data, validates it, backtests three forecasting models, and exports a 90-day forecast with an 80% range for the dashboard.

## Key results (data through Nov 26, 2026)

| Model | Avg miss at 7 days | 30 days | 90 days |
| --- | --- | --- | --- |
| Holt damped trend (selected) | 277 | 1,006 | 2,642 |
| 28-day trend | 286 | 1,081 | 3,251 |
| No change (baseline) | 335 | 1,105 | 2,795 |

Average absolute error in people, across 274 historical forecast dates. The damped-trend model wins at every horizon, but only modestly beats a "no change" baseline: the shelter census is driven by structural shifts that statistical models can't anticipate. The forecast is therefore shown with an empirical 80% range built from real past errors, not as a single number.

## How the pipeline works

| Step | Script | What it does |
| --- | --- | --- |
| 1 | `src/fetch_dhs_data.py` | Downloads the full DHS Daily Report from the NYC Open Data (Socrata) API |
| 2 | `src/clean_validate.py` | Fixes types, rejects duplicate dates, keeps missing days blank (never zero), checks that adults + children, household groups, and men + women each add up to their totals |
| 3 | `src/run_forecast.py` | Rolling-origin backtest of three models using only data available at each test date; picks the lowest 30-day error; writes the forecast, 80% range, scenarios and a plain-English brief |

Outputs (`outputs/*.csv`) load into Power BI as separate tables, kept apart from observed data.

## Run it yourself

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe src\fetch_dhs_data.py
.venv\Scripts\python.exe src\clean_validate.py
.venv\Scripts\python.exe src\run_forecast.py
```

## Limitations

- Citywide daily snapshots only: no unique individuals, length of stay, admissions, exits or shelter capacity.
- Forecasts are statistical projections, not official DHS forecasts. Scenarios are hypothetical sensitivity tests.
- Anomalies flag unusual daily changes, not their causes.

## Data source

[NYC Open Data: DHS Daily Report](https://data.cityofnewyork.us/Social-Services/DHS-Daily-Report/k46n-sa2m). This is an independent portfolio project, not affiliated with NYC DHS.

Built by Dhyan Rajamani.
