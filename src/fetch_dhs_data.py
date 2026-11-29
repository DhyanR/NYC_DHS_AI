"""Step 1: Download the NYC DHS Daily Report from NYC Open Data.

Saves the raw API response to data/raw/ so every later step works from the
same snapshot. Nothing is cleaned or changed here; that happens in Step 2.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import requests

# The same public dataset the Power BI dashboard uses (DHS Daily Report).
API_URL = "https://data.cityofnewyork.us/resource/k46n-sa2m.json"
# Socrata returns only 1,000 rows by default, so ask for all of them, oldest first.
PARAMS = {"$limit": 50000, "$order": "date_of_census"}

# Project folders, worked out from where this file lives (src/ -> project root).
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading from", API_URL)
    response = requests.get(API_URL, params=PARAMS, timeout=60)
    response.raise_for_status()  # stop with a clear error if the API fails
    records = response.json()

    if not records:
        raise SystemExit("The API returned no records. Stop and check the source.")

    # Save the untouched response.
    raw_path = RAW_DIR / "dhs_api_raw.json"
    raw_path.write_text(json.dumps(records, indent=2), encoding="utf-8")

    # Save a small summary of what was downloaded and when.
    columns = sorted({key for record in records for key in record})
    dates = sorted(r["date_of_census"][:10] for r in records if "date_of_census" in r)
    metadata = {
        "source": API_URL,
        "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "record_count": len(records),
        "first_date": dates[0] if dates else None,
        "last_date": dates[-1] if dates else None,
        "columns": columns,
    }
    (RAW_DIR / "download_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(f"Saved raw API records: {len(records):,}")
    print(f"Date range: {metadata['first_date']} to {metadata['last_date']}")
    print("Columns:")
    for column in columns:
        print("  -", column)


if __name__ == "__main__":
    main()