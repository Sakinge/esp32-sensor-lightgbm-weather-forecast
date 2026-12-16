"""
P2 -- Fetch Open-Meteo Historical Archive Data & Run Quality Audit.

Usage:
    python stage0/01_fetch.py Shanghai
    python stage0/01_fetch.py 31.2304 121.4737

Outputs:
    stage0/data/raw_<lat>_<lon>_<start>_<end>.csv
    stage0/out/P2_report.txt
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

START = "2023-12-01"
END = "2026-11-30"
TZ_NAME = os.environ.get("RAIN_TZ", "Asia/Shanghai")

HOURLY = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "surface_pressure",
    "pressure_msl",
    "precipitation",
    "cloud_cover",
    "cloud_cover_low",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "shortwave_radiation",
]

RAIN_MM = 0.1

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "out"


def resolve(argv: list[str]) -> tuple[float, float, str]:
    """Resolve CLI input as either a city name or explicit (lat, lon) coordinates."""
    if len(argv) >= 2:
        try:
            a, b = float(argv[0]), float(argv[1])
        except ValueError:
            a = b = None
        if a is not None:
            lat, lon = a, b
            if abs(lat) > 90 and abs(lon) <= 90:
                lat, lon = lon, lat
                print(f"[INFO] Swapped (lon, lat) order -> lat={lat}, lon={lon}")
            if abs(lat) > 90 or abs(lon) > 180:
                sys.exit(f"Coordinates out of range: lat={lat}, lon={lon}")
            return lat, lon, f"Coordinates ({lat}, {lon})"

    if not argv and os.environ.get("RAIN_LAT") and os.environ.get("RAIN_LON"):
        lat = float(os.environ["RAIN_LAT"])
        lon = float(os.environ["RAIN_LON"])
        return lat, lon, f"Env Coordinates ({lat}, {lon})"

    name = argv[0] if argv else "Shanghai"
    r = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": name, "count": 5, "language": "en", "format": "json"},
        timeout=30,
    )
    r.raise_for_status()
    hits = r.json().get("results") or []
    if not hits:
        sys.exit(f"Location not found: {name}. Pass explicit coords, e.g.: python stage0/01_fetch.py 31.2304 121.4737")

    best = hits[0]
    label = f"{name} ({best.get('admin1', '')})"
    if len(hits) > 1:
        print("[INFO] Multiple matches found; selecting top result:")
        for h in hits:
            print(f"    - {h.get('name')} / {h.get('admin1')} / {h.get('country')}"
                  f" ({h.get('latitude')}, {h.get('longitude')})")
    return float(best["latitude"]), float(best["longitude"]), label


def fetch(lat: float, lon: float) -> tuple[pd.DataFrame, dict]:
    r = requests.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params={
            "latitude": lat,
            "longitude": lon,
            "start_date": START,
            "end_date": END,
            "hourly": ",".join(HOURLY),
            "timezone": TZ_NAME,
        },
        timeout=120,
    )
    if r.status_code != 200:
        sys.exit(f"API error {r.status_code}: {r.text[:300]}")

    body = r.json()
    if "hourly" not in body:
        sys.exit(f"Missing hourly payload: {json.dumps(body)[:300]}")

    df = pd.DataFrame(body["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    meta = {
        "requested": [lat, lon],
        "grid_lat": body.get("latitude"),
        "grid_lon": body.get("longitude"),
        "elevation": body.get("elevation"),
        "tz": body.get("timezone"),
    }
    return df, meta


def auc_rank(y, s) -> float:
    """Compute ROC AUC via average-rank Mann-Whitney U formula."""
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    n = len(s)
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    ranks = np.empty(n)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    npos = y.sum()
    nneg = n - npos
    if npos == 0 or nneg == 0:
        return float("nan")
    return (ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def report(df: pd.DataFrame, meta: dict, label: str) -> str:
    lines: list[str] = []
    add = lines.append

    add("=" * 64)
    add(f"P2 Data Audit Report -- {label}")
    add("=" * 64)
    add(f"Requested Coords : {meta['requested'][0]}, {meta['requested'][1]}")
    add(f"Grid Cell Center : {meta['grid_lat']}, {meta['grid_lon']}")
    add(f"Elevation        : {meta['elevation']} m")
    add(f"Timezone         : {meta['tz']}")
    add(f"Time Range       : {df['time'].iloc[0]} -> {df['time'].iloc[-1]}")
    add(f"Rows             : {len(df)} (3-year hourly target ~26304)")

    gaps = df["time"].diff().dt.total_seconds().div(3600)
    bad = gaps[(gaps > 1) & gaps.notna()]
    add(f"Time Gaps        : {len(bad)}" + ("" if len(bad) == 0 else f" (max {bad.max():.0f}h)"))

    add("")
    add("-" * 64)
    add("1. Missing Values")
    add("-" * 64)
    na = df.isna().sum()
    na = na[na > 0]
    if len(na) == 0:
        add("No missing values detected.")
    else:
        for k, v in na.items():
            add(f"  {k:24s} {v:6d} rows ({v / len(df):.2%})")

    p = np.nan_to_num(df["precipitation"].to_numpy(dtype=float), nan=0.0)
    wet = p > RAIN_MM
    add("")
    add("-" * 64)
    add("2. Precipitation Statistics (Target Label Source)")
    add("-" * 64)
    add(f"Wet hours (> {RAIN_MM} mm/h) : {wet.mean():.2%}")
    add(f"Mean annual precip        : {p.sum() / 3:.0f} mm/yr")
    add(f"Peak hourly precip        : {p.max():.1f} mm")
    if wet.mean() < 0.01:
        add("[WARN] Positive rate < 1% (arid climate).")
    elif wet.mean() > 0.30:
        add("[WARN] Positive rate > 30% (very wet climate).")

    add("")
    add("3. Monthly Climatology")
    add("-" * 64)
    add(f"  {'Month':<8}{'Wet Hour %':>14}{'Mean Precip (mm)':>18}")
    m = df.set_index("time")
    for mon, g in m.groupby(m.index.month):
        gp = np.nan_to_num(g["precipitation"].to_numpy(dtype=float), nan=0.0)
        add(f"  {mon:<8}{(gp > RAIN_MM).mean():>13.1%}{gp.sum() / 3:>18.0f}")

    y = (np.roll(p, -1) > RAIN_MM)[:-1].astype(int)
    now = (p > RAIN_MM)[:-1].astype(int)
    add("")
    add("-" * 64)
    add("4. Persistence Baselines")
    add("-" * 64)
    add(f"Samples                : {len(y)}")
    add(f"Next-1h wet rate       : {y.mean():.2%}")
    add(f"Climatology AUC        : {auc_rank(y, np.zeros(len(y))):.4f}")
    add(f"Persistence (mm/h) AUC : {auc_rank(y, p[:-1]):.4f}")
    add(f"Persistence (0/1) AUC  : {auc_rank(y, now.astype(float)):.4f}")
    a = y[now == 1].mean() if (now == 1).any() else float("nan")
    b = y[now == 0].mean() if (now == 0).any() else float("nan")
    add(f"Wet now -> Wet +1h     : {a:.1%}")
    add(f"Dry now -> Wet +1h     : {b:.1%}")
    add(f"Persistence odds ratio : {a / b:.1f}x")

    dry = now == 0
    add("")
    add(f"Onset Subset (dry now, {dry.sum()} hours):")
    add(f"  True rain onsets     : {y[dry].sum()} ({y[dry].mean():.2%})")
    add(f"  Persistence AUC      : {auc_rank(y[dry], p[:-1][dry]):.4f}")
    add("=" * 64)
    return "\n".join(lines)


def main() -> None:
    argv = sys.argv[1:]
    lat, lon, label = resolve(argv)

    DATA.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    csv = DATA / f"raw_{lat:.3f}_{lon:.3f}_{START}_{END}.csv"

    if csv.exists():
        print(f"[SKIP] Using cached {csv.name}")
        df = pd.read_csv(csv, parse_dates=["time"])
        meta = json.loads((DATA / (csv.stem + ".meta.json")).read_text(encoding="utf-8"))
    else:
        print(f"[FETCH] {label}  {START} -> {END}")
        df, meta = fetch(lat, lon)
        df.to_csv(csv, index=False)
        (DATA / (csv.stem + ".meta.json")).write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[SAVED] {csv}")

    text = report(df, meta, label)
    rpt = OUT / "P2_report.txt"
    rpt.write_text(text, encoding="utf-8")

    print(f"\nrows={len(df)}  cols={df.shape[1]}  file={csv.name}")
    print(f"report -> {rpt}")


if __name__ == "__main__":
    main()
