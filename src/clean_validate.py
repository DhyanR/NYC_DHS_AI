"""Step 2: Clean and validate the raw DHS census download.

Reads data/raw/dhs_api_raw.json (made by Step 1) and writes:
  data/processed/dhs_clean_daily.csv        one row per calendar day
  data/processed/missing_dates.csv          days with no published census
  data/processed/reconciliation_issues.csv  days where the parts don't add up
  data/processed/monthly_census_summary.csv monthly average census + completeness

Rules (the same ones the Power BI Data Quality page follows):
  * one row per date; duplicates are reported, never silently kept
  * missing days stay blank; they are never filled with zero or estimated
  * parts must add up to totals; failures are reported, not forced
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "dhs_api_raw.json"
OUT_DIR = ROOT / "data" / "processed"

DATE = "date_of_census"
TOTAL = "total_individuals_in_shelter"
ADULTS = "total_adults_in_shelter"
CHILDREN = "total_children_in_shelter"
SINGLE_ADULTS = "total_single_adults_in_shelter"
# Note: the API spells this field with a trailing underscore. We keep the
# official name rather than renaming it, so it always matches the source.
FAMILY_PEOPLE = "total_individuals_in_families_with_children_in_shelter_"
ADULT_FAMILY_PEOPLE = "individuals_in_adult_families_in_shelter"
MEN = "single_adult_men_in_shelter"
WOMEN = "single_adult_women_in_shelter"

# Each check: name, the parts, and the total they should add up to.
CHECKS = [
    ("adults_plus_children", [ADULTS, CHILDREN], TOTAL),
    ("household_groups", [SINGLE_ADULTS, FAMILY_PEOPLE, ADULT_FAMILY_PEOPLE], TOTAL),
    ("men_plus_women", [MEN, WOMEN], SINGLE_ADULTS),
]


def load_raw():
    if not RAW_FILE.exists():
        raise SystemExit("Missing raw file. Run src\\fetch_dhs_data.py first.")
    records = json.loads(RAW_FILE.read_text(encoding="utf-8"))
    df = pd.DataFrame(records)

    needed = {DATE, TOTAL}
    for _, parts, total in CHECKS:
        needed.update(parts + [total])
    missing_cols = needed - set(df.columns)
    if missing_cols:
        raise SystemExit(f"Source columns changed. Missing: {sorted(missing_cols)}")
    return df


def clean(df):
    df = df.copy()
    # The API sends dates as text like 2026-11-16T00:00:00.000; keep the date part.
    df[DATE] = pd.to_datetime(df[DATE].str[:10], format="%Y-%m-%d")
    # The API sends every number as text; convert, and anything unreadable becomes blank.
    number_cols = [c for c in df.columns if c != DATE]
    df[number_cols] = df[number_cols].apply(pd.to_numeric, errors="coerce").astype("Int64")
    return df.sort_values(DATE)


def check_duplicates(df):
    dupes = df[df.duplicated(DATE, keep=False)]
    if not dupes.empty:
        dupes.to_csv(OUT_DIR / "duplicate_dates.csv", index=False)
        raise SystemExit(
            f"{dupes[DATE].nunique()} dates appear more than once. "
            "See data/processed/duplicate_dates.csv. Stop and investigate."
        )


def add_missing_days(df):
    """Put every calendar day in the table; days with no census stay blank."""
    calendar = pd.date_range(df[DATE].min(), df[DATE].max(), freq="D")
    full = df.set_index(DATE).reindex(calendar)
    full.index.name = DATE
    full["is_missing"] = full[TOTAL].isna()
    missing = full.index[full["is_missing"]]
    pd.DataFrame({DATE: missing.date}).to_csv(OUT_DIR / "missing_dates.csv", index=False)
    return full.reset_index(), list(missing.date)


def reconcile(df):
    """Flag reported days where the parts do not add up to their total."""
    reported = df[~df["is_missing"]]
    issues = []
    results = {}
    for name, parts, total in CHECKS:
        diff = reported[parts].sum(axis=1, min_count=len(parts)) - reported[total]
        bad = reported[diff.fillna(0) != 0]
        results[name] = len(bad)
        for _, row in bad.iterrows():
            issues.append({"check": name, DATE: row[DATE].date(),
                           "parts_sum": row[parts].sum(), "total": row[total]})
    pd.DataFrame(issues, columns=["check", DATE, "parts_sum", "total"]).to_csv(
        OUT_DIR / "reconciliation_issues.csv", index=False
    )
    return results


def monthly_summary(df):
    """Average daily census per month, with a flag for incomplete months."""
    monthly = df.set_index(DATE).resample("MS").agg(
        avg_daily_census=(TOTAL, "mean"),
        days_reported=(TOTAL, "count"),
    )
    monthly["days_in_month"] = monthly.index.days_in_month
    monthly["is_complete_month"] = monthly["days_reported"] == monthly["days_in_month"]
    monthly["avg_daily_census"] = monthly["avg_daily_census"].round(1)
    monthly.index.name = "month_start"
    monthly.to_csv(OUT_DIR / "monthly_census_summary.csv")
    return monthly


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = clean(load_raw())
    check_duplicates(df)
    full, missing = add_missing_days(df)
    results = reconcile(full)
    monthly = monthly_summary(full)
    full.to_csv(OUT_DIR / "dhs_clean_daily.csv", index=False)

    latest = full[~full["is_missing"]].iloc[-1]
    print(f"Reported days: {(~full['is_missing']).sum():,} "
          f"({full[DATE].min().date()} to {full[DATE].max().date()})")
    print(f"Missing days: {len(missing)} {[str(d) for d in missing]}")
    for name, count in results.items():
        status = "OK" if count == 0 else "CHECK reconciliation_issues.csv"
        print(f"Reconciliation {name}: {count} failing days -> {status}")
    print(f"Incomplete months: {(~monthly['is_complete_month']).sum()}")
    print(f"Latest census: {latest[TOTAL]:,.0f} on {latest[DATE].date()} "
          "(compare with the Power BI Latest Census)")
    print("Saved files to data/processed/")


if __name__ == "__main__":
    main()
