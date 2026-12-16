"""
P6.6 Step 1 -- Fetch 5x5 Regional Archive Grid Around Station Coordinates.

Grid offsets: -0.5, -0.25, 0, +0.25, +0.5 deg (~25 km spacing).

Usage:
    RAIN_LAT=31.2304 RAIN_LON=121.4737 python stage0/06_grid_fetch.py

Outputs:
    stage0/data/grid_row_0..4.csv
    stage0/data/grid_5x5.csv
    stage0/data/grid_5x5.meta.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

LAT = float(os.environ.get("RAIN_LAT", "31.2304"))
LON = float(os.environ.get("RAIN_LON", "121.4737"))
TZ_NAME = os.environ.get("RAIN_TZ", "Asia/Shanghai")
START, END = "2023-12-01", "2026-11-30"

OFFSETS = [-0.5, -0.25, 0.0, 0.25, 0.5]
VARS = [
    "precipitation",
    "relative_humidity_2m",
    "surface_pressure",
    "wind_speed_10m",
    "wind_direction_10m",
]

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

SLEEP_BETWEEN = 22
MAX_RETRY = 6


def fetch_row(dlat: float, row_idx: int) -> list[dict]:
    lats = ",".join([f"{LAT + dlat:.4f}"] * len(OFFSETS))
    lons = ",".join([f"{LON + dlon:.4f}" for dlon in OFFSETS])

    for attempt in range(1, MAX_RETRY + 1):
        try:
            r = requests.get(
                "https://archive-api.open-meteo.com/v1/archive",
                params={
                    "latitude": lats, "longitude": lons,
                    "start_date": START, "end_date": END,
                    "hourly": ",".join(VARS),
                    "timezone": TZ_NAME,
                },
                timeout=240,
            )
        except Exception as exc:
            wait = 15 * attempt
            print(f"\n    [Network error {type(exc).__name__}] retrying in {wait}s ({attempt}/{MAX_RETRY})")
            time.sleep(wait)
            continue

        if r.status_code == 200:
            body = r.json()
            if isinstance(body, list):
                cost = r.headers.get("X-RateLimit-Cost", "?")
                print(f"ok (cost={cost})")
                return body
            sys.exit(f"Unexpected response payload: {str(body)[:200]}")

        if r.status_code == 429:
            wait = 25 * attempt
            print(f"\n    [429 rate limit] waiting {wait}s ({attempt}/{MAX_RETRY})")
            time.sleep(wait)
            continue

        sys.exit(f"API error {r.status_code}: {r.text[:300]}")

    sys.exit("Max retries exhausted.")


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    out_csv = DATA / "grid_5x5.csv"
    meta_path = DATA / "grid_5x5.meta.json"

    if out_csv.exists():
        print(f"[SKIP] {out_csv.name} already exists")
        return

    meta = {"center": [LAT, LON], "offsets": OFFSETS, "vars": VARS, "points": []}

    for i, dlat in enumerate(OFFSETS):
        row_csv = DATA / f"grid_row_{i}.csv"
        if row_csv.exists():
            print(f"[SKIP] Row {i + 1}/5 already cached: {row_csv.name}")
            body = None
        else:
            print(f"[FETCH] Row {i + 1}/5 dlat={dlat:+.2f} ...", end=" ", flush=True)
            body = fetch_row(dlat, i)

            t = pd.to_datetime(body[0]["hourly"]["time"])
            cols = {"time": t}
            for j, item in enumerate(body):
                for v in VARS:
                    cols[f"{v}_{i}_{j}"] = pd.to_numeric(
                        pd.Series(item["hourly"][v]), errors="coerce")
                if not (pd.to_datetime(item["hourly"]["time"]) == t).all():
                    sys.exit(f"Timestamp mismatch at cell ({i}, {j})")
            pd.DataFrame(cols).to_csv(row_csv, index=False, float_format="%.2f")
            print(f"     saved {row_csv.name}")

            if i < len(OFFSETS) - 1:
                print(f"     waiting {SLEEP_BETWEEN}s (rate limit)...")
                time.sleep(SLEEP_BETWEEN)

        if body is not None:
            for j, item in enumerate(body):
                meta["points"].append({
                    "i": i, "j": j, "dlat": dlat, "dlon": OFFSETS[j],
                    "grid_lat": item.get("latitude"), "grid_lon": item.get("longitude"),
                    "elevation": item.get("elevation"),
                })

    print("\n[MERGE]")
    df = None
    for i in range(len(OFFSETS)):
        f = pd.read_csv(DATA / f"grid_row_{i}.csv", parse_dates=["time"])
        df = f if df is None else df.merge(f, on="time", how="inner")
    df = df.sort_values("time").reset_index(drop=True)

    print(f"  {len(df)} rows x {df.shape[1]} cols")
    df.to_csv(out_csv, index=False, float_format="%.2f")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  saved {out_csv.name} ({out_csv.stat().st_size / 1e6:.1f} MB)")

    center = df["precipitation_2_2"].to_numpy()
    print("\n[AUDIT]")
    print(f"  Center wet hour share : {np.mean(center > 0.1):.2%}")
    print(f"  Center total precip   : {center.sum():.0f} mm")
    for name, i, j in [("North", 0, 2), ("South", 4, 2), ("East", 2, 4), ("West", 2, 0)]:
        a = df[f"precipitation_{i}_{j}"].to_numpy()
        print(f"  {name:6s} wet share {np.mean(a > 0.1):5.2%}  sum {a.sum():7.1f} mm")

    print("\nNext: python stage0/07_spatial.py")


if __name__ == "__main__":
    main()
