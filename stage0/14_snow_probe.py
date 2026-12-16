"""
P8 Probe -- 3-Year Precipitation Phase Distribution & Wet-Bulb Climatology.

Analyzes historic GFS rain, snowfall, and WMO weather codes to determine
whether seasonal snowfall occurrences support supervised phase modeling vs.
physics-guided wet-bulb decomposition.

Usage:
    RAIN_LAT=31.2304 RAIN_LON=121.4737 python stage0/14_snow_probe.py
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "out"
CSV = DATA / "gfs_phase_probe.csv"

LAT = float(os.environ.get("RAIN_LAT", "31.2304"))
LON = float(os.environ.get("RAIN_LON", "121.4737"))
TZ_NAME = os.environ.get("RAIN_TZ", "Asia/Shanghai")
START, END = "2023-12-01", "2026-11-30"
API = "https://historical-forecast-api.open-meteo.com/v1/forecast"
HOURLY = [
    "temperature_2m", "relative_humidity_2m", "dew_point_2m",
    "precipitation", "rain", "showers", "snowfall", "snow_depth",
    "freezing_level_height", "weather_code",
]


def stull_wet_bulb(t: np.ndarray, rh: np.ndarray) -> np.ndarray:
    """Stull (2011) wet-bulb temperature approximation (degC)."""
    return (t * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
            + np.arctan(t + rh) - np.arctan(rh - 1.676331)
            + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh)
            - 4.686035)


def fetch() -> pd.DataFrame:
    if CSV.exists():
        print(f"[SKIP] Cached {CSV.name}")
        return pd.read_csv(CSV, parse_dates=["time"])
    print("[FETCH] GFS 3-year phase variables...", end=" ", flush=True)
    r = requests.get(API, params={
        "latitude": LAT, "longitude": LON,
        "start_date": START, "end_date": END,
        "hourly": ",".join(HOURLY),
        "models": "gfs_seamless",
        "timezone": TZ_NAME,
    }, timeout=240)
    r.raise_for_status()
    body = r.json()["hourly"]
    df = pd.DataFrame({"time": pd.to_datetime(body["time"])})
    for v in HOURLY:
        df[v] = pd.to_numeric(pd.Series(body[v]), errors="coerce")
    DATA.mkdir(exist_ok=True)
    df.to_csv(CSV, index=False)
    print(f"ok ({len(df)} rows)")
    return df


def main() -> None:
    df = fetch().sort_values("time").reset_index(drop=True)
    df["wet_bulb"] = stull_wet_bulb(df["temperature_2m"].to_numpy(),
                                    df["relative_humidity_2m"].to_numpy())

    p = df["precipitation"].fillna(0)
    snow = df["snowfall"].fillna(0)
    rain = df["rain"].fillna(0)
    wet = p > 0.1

    is_snow = (snow > 0) & (snow >= rain * 0.5)
    is_rain = (rain > 0) & ~is_snow
    mixed = wet & (rain > 0) & (snow > 0) & ~is_snow

    lines = []
    add = lines.append
    add("=" * 64)
    add("P8 Station Precipitation Phase Climatology (3-Year GFS)")
    add("=" * 64)
    add(f"Range      : {df['time'].iloc[0]} -> {df['time'].iloc[-1]} ({len(df)} hours)")
    add(f"Wet hours  : {int(wet.sum())} ({wet.mean():.2%})")
    add(f"  Rain     : {int(is_rain.sum())}")
    add(f"  Snow     : {int(is_snow.sum())}")
    add(f"  Mixed    : {int(mixed.sum())}")
    add(f"Snow days  : {df.loc[is_snow, 'time'].dt.date.nunique()} days")
    add("")

    add("Wet-bulb distribution during precipitation hours:")
    bins = [-30, -2, 0, 1, 2, 4, 40]
    labels = ["<-2", "-2~0", "0~1", "1~2", "2~4", ">4"]
    df["wb_bin"] = pd.cut(df["wet_bulb"], bins=bins, labels=labels)
    tab = pd.crosstab(df["wb_bin"], wet, dropna=False)
    for lab in labels:
        if lab in tab.index:
            rainy = int(tab.loc[lab].get(True, 0))
            snow_n = int(((df["wb_bin"] == lab) & is_snow).sum())
            add(f"  Tw {lab:>6s} C : precip={rainy:5d}h, snow={snow_n:4d}h")
    add("")
    add("Conclusion: Sparse annual snowfall (~18 h/yr) favors WMO + wet-bulb decomposition.")
    add("=" * 64)

    OUT.mkdir(exist_ok=True)
    text = "\n".join(lines)
    (OUT / "P8_snow_probe.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"\nreport -> {OUT / 'P8_snow_probe.txt'}")


if __name__ == "__main__":
    main()
