"""Step 3: Backtest three forecasting models, pick the most accurate,
and forecast the NYC DHS shelter census 90 days ahead.

Reads data/processed/dhs_clean_daily.csv (made by Step 2) and writes to outputs/:
  backtest_results.csv   every historical test: what each model predicted vs what happened
  model_performance.csv  average error per model at 7, 30 and 90 days ahead
  forecast_results.csv   the chosen model's next 90 days, with an 80% range
  scenario_results.csv   the forecast under four hypothetical daily changes
  planning_brief.txt     a plain-English summary built only from these numbers
  run_metadata.json      when this ran, on which data, and which model won

The key rule: when we test a past date, the model only sees data up to that
date. Using later data would be cheating ("data leakage").
"""
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

ROOT = Path(__file__).resolve().parents[1]
CLEAN_FILE = ROOT / "data" / "processed" / "dhs_clean_daily.csv"
OUT_DIR = ROOT / "outputs"

DATE = "date_of_census"
TOTAL = "total_individuals_in_shelter"

HORIZON = 90                   # forecast this many days ahead
REPORT_HORIZONS = [7, 30, 90]  # summarise errors at these lead days
MIN_TRAIN_DAYS = 90            # a model needs at least this much history
ORIGIN_STEP_DAYS = 7           # test one past "pretend today" every week
MIN_ERRORS_FOR_RANGE = 8       # need this many past errors to show a range
SCENARIOS = {                  # hypothetical extra people per day
    "Baseline": 0,
    "Higher growth (+150/day)": 150,
    "Lower growth (-150/day)": -150,
    "Custom (+50/day)": 50,
}
MODELS = ["last_value", "28_day_drift", "holt_damped"]


def fit_predict(history, days, model_name):
    """Forecast `days` ahead using only the history it is given."""
    # A missing day is filled with the day before it (past data only, never zero).
    train = history.ffill().dropna()
    last = float(train.iloc[-1])
    if model_name == "last_value":
        # Tomorrow and every day after look like today.
        return np.full(days, last)
    if model_name == "28_day_drift":
        # Continue the average daily change of the last 28 days.
        slope = (last - float(train.iloc[-29])) / 28
        return np.maximum(0, last + slope * np.arange(1, days + 1))
    if model_name == "holt_damped":
        # Learns the current level and trend, and eases the trend off over time.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = ExponentialSmoothing(
                train.to_numpy(dtype=float), trend="add", damped_trend=True,
                initialization_method="estimated",
            ).fit(optimized=True)
        return np.maximum(0, fitted.forecast(days))
    raise ValueError(f"Unknown model: {model_name}")


def load_series():
    if not CLEAN_FILE.exists():
        raise SystemExit("Missing clean CSV. Run src\\clean_validate.py first.")
    df = pd.read_csv(CLEAN_FILE, parse_dates=[DATE])
    series = df.set_index(DATE)[TOTAL].astype(float).asfreq("D")
    if series.dropna().size < MIN_TRAIN_DAYS + HORIZON:
        raise SystemExit("Insufficient training data for backtesting.")
    return series


def backtest(series):
    """Pretend to stand on many past dates, forecast, and compare with reality."""
    first_origin = series.index[0] + pd.Timedelta(days=MIN_TRAIN_DAYS)
    last_origin = series.index[-1] - pd.Timedelta(days=HORIZON)
    origins = pd.date_range(first_origin, last_origin, freq=f"{ORIGIN_STEP_DAYS}D")

    rows = []
    for origin in origins:
        history = series[:origin]  # only what was known on that date
        if pd.isna(history.iloc[-1]):
            continue  # skip origins that fall on a missing day
        future = series[origin + pd.Timedelta(days=1): origin + pd.Timedelta(days=HORIZON)]
        for model in MODELS:
            predicted = fit_predict(history, HORIZON, model)
            for lead, (target_date, actual) in enumerate(future.items(), start=1):
                if pd.isna(actual):
                    continue  # no actual census that day, so nothing to score
                rows.append({
                    "ForecastOrigin": origin.date(), "TargetDate": target_date.date(),
                    "ModelName": model, "Horizon": HORIZON, "LeadDay": lead,
                    "ActualCensus": actual, "PredictedCensus": round(predicted[lead - 1], 1),
                })
    results = pd.DataFrame(rows)
    results["Error"] = (results["ActualCensus"] - results["PredictedCensus"]).round(1)
    return results


def score(backtests):
    """Average error per model at each reporting horizon."""
    rows = []
    for (model, lead), group in backtests.groupby(["ModelName", "LeadDay"]):
        if lead not in REPORT_HORIZONS:
            continue
        errors = group["Error"]
        rows.append({
            "ModelName": model, "Horizon": lead,
            "MAE": round(errors.abs().mean(), 1),
            "RMSE": round(np.sqrt((errors ** 2).mean()), 1),
            "BiasActualMinusPredicted": round(errors.mean(), 1),
            "ForecastOriginCount": group["ForecastOrigin"].nunique(),
        })
    return pd.DataFrame(rows).sort_values(["Horizon", "MAE"])


def forecast(series, model, backtests, run_utc):
    """Forecast from the latest census, with an 80% range from past errors."""
    origin = series.dropna().index[-1]
    predicted = fit_predict(series[:origin], HORIZON, model)
    past = backtests[backtests["ModelName"] == model]
    rows = []
    for lead in range(1, HORIZON + 1):
        errors = past.loc[past["LeadDay"] == lead, "Error"]
        lower = upper = np.nan  # left blank, never invented, if too few past errors
        if len(errors) >= MIN_ERRORS_FOR_RANGE:
            lower = max(0, predicted[lead - 1] + errors.quantile(0.10))
            upper = max(0, predicted[lead - 1] + errors.quantile(0.90))
        rows.append({
            "ForecastDate": (origin + pd.Timedelta(days=lead)).date(),
            "ForecastOrigin": origin.date(), "HorizonDay": lead, "ModelName": model,
            "PredictedCensus": round(predicted[lead - 1]),
            "Lower80": None if np.isnan(lower) else round(lower),
            "Upper80": None if np.isnan(upper) else round(upper),
            "RunUTC": run_utc,
        })
    return pd.DataFrame(rows)


def scenarios(forecast_df):
    """Add a hypothetical number of extra people each day, building up over time."""
    rows = []
    for name, per_day in SCENARIOS.items():
        for _, r in forecast_df.iterrows():
            rows.append({
                "ScenarioName": name, "ForecastDate": r["ForecastDate"],
                "HorizonDay": r["HorizonDay"], "AssumedAdditionalPeoplePerDay": per_day,
                "ScenarioCensus": max(0, r["PredictedCensus"] + per_day * r["HorizonDay"]),
            })
    return pd.DataFrame(rows)


def write_brief(series, model, performance, forecast_df):
    origin = series.dropna().index[-1]
    actual = series[origin]
    day30 = forecast_df.loc[forecast_df["HorizonDay"] == 30].iloc[0]
    chosen30 = performance[(performance["ModelName"] == model) & (performance["Horizon"] == 30)].iloc[0]
    naive30 = performance[(performance["ModelName"] == "last_value") & (performance["Horizon"] == 30)].iloc[0]
    range_text = (f"an 80% range of {day30['Lower80']:,.0f} to {day30['Upper80']:,.0f}"
                  if pd.notna(day30["Lower80"]) else "no range (too few past errors)")
    brief = (
        f"As of {origin.date()}, the observed NYC DHS shelter census was {actual:,.0f}.\n"
        f"The selected model ({model}) projects {day30['PredictedCensus']:,.0f} people "
        f"on {day30['ForecastDate']}, with {range_text}.\n"
        f"In {chosen30['ForecastOriginCount']} historical 30-day backtests, this model missed "
        f"by {chosen30['MAE']:,.0f} people on average (MAE), versus {naive30['MAE']:,.0f} "
        f"for the 'no change' baseline.\n"
        "Scenarios add an assumed number of people per day; they are sensitivity tests, "
        "not observed admissions, exits or placements.\n"
        "This is a statistical projection from public citywide census data, not an official "
        "DHS forecast, and it does not explain causes."
    )
    (OUT_DIR / "planning_brief.txt").write_text(brief, encoding="utf-8")
    return brief


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    series = load_series()

    print("Backtesting (this can take a minute)...")
    backtests = backtest(series)
    performance = score(backtests)
    chosen = performance[performance["Horizon"] == 30].iloc[0]["ModelName"]

    forecast_df = forecast(series, chosen, backtests, run_utc)
    scenario_df = scenarios(forecast_df)

    backtests.to_csv(OUT_DIR / "backtest_results.csv", index=False)
    performance.to_csv(OUT_DIR / "model_performance.csv", index=False)
    forecast_df.to_csv(OUT_DIR / "forecast_results.csv", index=False)
    scenario_df.to_csv(OUT_DIR / "scenario_results.csv", index=False)
    brief = write_brief(series, chosen, performance, forecast_df)

    metadata = {
        "run_utc": run_utc,
        "source_max_date": str(series.dropna().index[-1].date()),
        "chosen_model": chosen,
        "selection_rule": "lowest MAE at 30 days ahead",
        "backtest_origins": int(backtests["ForecastOrigin"].nunique()),
        "horizon_days": HORIZON,
    }
    (OUT_DIR / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nModel comparison (average miss in people, lower is better):")
    print(performance.to_string(index=False))
    print(f"\nChosen model: {chosen}\n")
    print(brief)
    print("\nSaved files to outputs/")


if __name__ == "__main__":
    main()
