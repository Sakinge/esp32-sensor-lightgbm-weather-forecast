"""
P6.7 -- Reanalysis vs. ECMWF Operational Forecast Distribution-Shift Audit.

Usage:
    RAIN_LAT=31.2304 RAIN_LON=121.4737 python stage0/08_forecast_check.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.metrics import roc_auc_score

RAIN_MM = 0.1
LAT = float(os.environ.get("RAIN_LAT", "31.2304"))
LON = float(os.environ.get("RAIN_LON", "121.4737"))
TZ_NAME = os.environ.get("RAIN_TZ", "Asia/Shanghai")
START, END = "2023-12-01", "2026-11-30"
MODEL = "ecmwf_ifs025"

OFFSETS = [-0.5, -0.25, 0.0, 0.25, 0.5]
CENTER_VARS = [
    "temperature_2m", "relative_humidity_2m", "dew_point_2m",
    "surface_pressure", "pressure_msl", "precipitation",
    "cloud_cover", "cloud_cover_low", "wind_speed_10m", "wind_direction_10m",
    "wind_gusts_10m", "shortwave_radiation",
]
GRID_VARS = ["precipitation", "relative_humidity_2m", "surface_pressure",
             "wind_speed_10m", "wind_direction_10m"]

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "out"

PARAMS = dict(n_estimators=3000, learning_rate=0.03, num_leaves=31,
              min_child_samples=50, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, reg_lambda=1.0, random_state=42, verbose=-1)

API = "https://historical-forecast-api.open-meteo.com/v1/forecast"
SLEEP = 22


def get(url, params, tries=6):
    for a in range(1, tries + 1):
        try:
            r = requests.get(url, params=params, timeout=240)
        except Exception as exc:
            w = 15 * a
            print(f"\n    [Network {type(exc).__name__}] retrying in {w}s ({a}/{tries})")
            time.sleep(w)
            continue
        if r.status_code == 200:
            return r
        if r.status_code == 429:
            w = 25 * a
            print(f"\n    [429] waiting {w}s ({a}/{tries})")
            time.sleep(w)
            continue
        sys.exit(f"HTTP {r.status_code}: {r.text[:200]}")
    sys.exit("Max retries exhausted.")


def fetch_center():
    f = DATA / "fc_center.csv"
    if f.exists():
        print("[SKIP] fc_center.csv")
        return
    print("[FETCH] Forecast center point...", end=" ", flush=True)
    r = get(API, {"latitude": LAT, "longitude": LON,
                  "start_date": START, "end_date": END,
                  "hourly": ",".join(CENTER_VARS),
                  "timezone": TZ_NAME, "models": MODEL})
    d = r.json()["hourly"]
    df = pd.DataFrame({"time": pd.to_datetime(d["time"])})
    for v in CENTER_VARS:
        df[v] = pd.to_numeric(pd.Series(d[v]), errors="coerce")
    df.to_csv(f, index=False, float_format="%.2f")
    print(f"ok ({len(df)} rows, cost={r.headers.get('X-RateLimit-Cost')})")
    time.sleep(SLEEP)


def fetch_grid_row(i):
    f = DATA / f"fc_grid_row_{i}.csv"
    if f.exists():
        print(f"[SKIP] fc_grid_row_{i}.csv")
        return
    dlat = OFFSETS[i]
    lats = ",".join([f"{LAT + dlat:.4f}"] * 5)
    lons = ",".join([f"{LON + o:.4f}" for o in OFFSETS])
    print(f"[FETCH] Forecast grid row {i + 1}/5...", end=" ", flush=True)
    r = get(API, {"latitude": lats, "longitude": lons,
                  "start_date": START, "end_date": END,
                  "hourly": ",".join(GRID_VARS),
                  "timezone": TZ_NAME, "models": MODEL})
    body = r.json()
    if not isinstance(body, list):
        sys.exit(f"Unexpected payload: {str(body)[:200]}")
    t = pd.to_datetime(body[0]["hourly"]["time"])
    cols = {"time": t}
    for j, item in enumerate(body):
        for v in GRID_VARS:
            cols[f"{v}_{i}_{j}"] = pd.to_numeric(pd.Series(item["hourly"][v]), errors="coerce")
    pd.DataFrame(cols).to_csv(f, index=False, float_format="%.2f")
    print(f"ok (cost={r.headers.get('X-RateLimit-Cost')})")
    if i < 4:
        time.sleep(SLEEP)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def auc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else float("nan")


def run(df, feats):
    n = len(df)
    cut = int(n * 0.7)
    cut2 = int(cut * 0.85)
    tr, va, te = df.iloc[:cut2], df.iloc[cut2:cut], df.iloc[cut:]
    spw = (len(tr) - tr["y"].sum()) / max(tr["y"].sum(), 1)
    m = LGBMClassifier(scale_pos_weight=spw, **PARAMS)
    m.fit(tr[feats].to_numpy(), tr["y"].to_numpy(),
          eval_set=[(va[feats].to_numpy(), va["y"].to_numpy())],
          eval_metric="auc", callbacks=[early_stopping(100, verbose=False), log_evaluation(0)])
    p = m.predict_proba(te[feats].to_numpy())[:, 1]
    onset = (te["precipitation"] <= RAIN_MM).to_numpy()
    return {"total": auc(te["y"], p), "onset": auc(te["y"][onset], p[onset]),
            "trees": int(getattr(m, "best_iteration_", 0) or m.n_estimators_), "n": len(feats)}


def main():
    fetch_center()
    for i in range(5):
        fetch_grid_row(i)

    featmod = load_module("featmod", ROOT / "02_features.py")
    spmod = load_module("spmod", ROOT / "07_spatial.py")
    SPATIAL = spmod.SPATIAL

    obs = pd.read_csv(DATA / "features.csv", parse_dates=["time"]).sort_values("time")
    obs_feats = [c for c in obs.columns if c not in ("time", "y")]
    obs_grid = pd.read_csv(DATA / "grid_5x5.csv", parse_dates=["time"]).sort_values("time")
    obs_sp = spmod.build_spatial(obs_grid)
    obs_sp.insert(0, "time", obs_grid["time"].to_numpy())

    fc_raw = pd.read_csv(DATA / "fc_center.csv", parse_dates=["time"]).sort_values("time")
    fc_df = featmod.add_provided_features(featmod.build_features(fc_raw.copy()))
    fc_feats = [c for c in fc_df.columns if c not in ("time", "y")]
    fc_built = fc_df.dropna(subset=fc_feats + ["y"]).reset_index(drop=True)

    frames = [pd.read_csv(DATA / f"fc_grid_row_{i}.csv", parse_dates=["time"]) for i in range(5)]
    fc_grid = frames[0]
    for f in frames[1:]:
        fc_grid = fc_grid.merge(f, on="time", how="inner")
    fc_grid = fc_grid.sort_values("time").reset_index(drop=True)
    fc_sp = spmod.build_spatial(fc_grid)
    fc_sp.insert(0, "time", fc_grid["time"].to_numpy())

    y_ref = obs[["time", "y"]]
    A = obs.merge(obs_sp, on="time")[["time", "y"] + obs_feats + SPATIAL].dropna().reset_index(drop=True)
    B = A.copy()
    C = fc_built.drop(columns=["y"]).merge(fc_sp, on="time").merge(y_ref, on="time")
    C = C.dropna(subset=obs_feats + SPATIAL + ["y"]).reset_index(drop=True)

    common = set(A["time"]) & set(C["time"])
    A = A[A["time"].isin(common)].sort_values("time").reset_index(drop=True)
    B = B[B["time"].isin(common)].sort_values("time").reset_index(drop=True)
    C = C[C["time"].isin(common)].sort_values("time").reset_index(drop=True)

    ra = run(A, obs_feats)
    rb = run(B, obs_feats + SPATIAL)
    rc = run(C, obs_feats + SPATIAL)

    lines = [
        "=" * 76,
        "P6.7 Distribution-Shift Check: Reanalysis vs. ECMWF Historical Forecast",
        "=" * 76,
        f"Model: {MODEL}  Common samples: {len(A)}",
        f"  A. Archive point      : Total={ra['total']:.4f}  Onset={ra['onset']:.4f}",
        f"  B. Archive + spatial  : Total={rb['total']:.4f}  Onset={rb['onset']:.4f}",
        f"  C. Forecast + spatial : Total={rc['total']:.4f}  Onset={rc['onset']:.4f}",
        "=" * 76,
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "P6_forecast.txt").write_text("\n".join(lines), encoding="utf-8")
    with open(OUT / "P6_forecast.json", "w", encoding="utf-8") as fh:
        json.dump({"A": ra, "B": rb, "C": rc, "model": MODEL, "n": len(A)}, fh, indent=2)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
