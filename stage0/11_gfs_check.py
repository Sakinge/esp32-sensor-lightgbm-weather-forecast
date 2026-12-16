"""
P6.8 -- Verify True Hourly Operational Forecast Feasibility Using GFS (`gfs_seamless`).

Usage:
    RAIN_LAT=31.2304 RAIN_LON=121.4737 python stage0/11_gfs_check.py

Outputs:
    stage0/data/gfs_center.csv
    stage0/data/gfs_grid_row_0..4.csv
    stage0/out/P6_gfs.txt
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
MODEL = "gfs_seamless"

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
API = "https://historical-forecast-api.open-meteo.com/v1/forecast"
SLEEP = 22

PARAMS = dict(n_estimators=3000, learning_rate=0.03, num_leaves=31,
              min_child_samples=50, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, reg_lambda=1.0, random_state=42, verbose=-1)


def get(params, tries=6):
    for a in range(1, tries + 1):
        try:
            r = requests.get(API, params=params, timeout=240)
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
    f = DATA / "gfs_center.csv"
    if f.exists():
        print("[SKIP] gfs_center.csv")
        return
    print("[FETCH] GFS center point...", end=" ", flush=True)
    r = get({"latitude": LAT, "longitude": LON, "start_date": START, "end_date": END,
             "hourly": ",".join(CENTER_VARS), "timezone": TZ_NAME, "models": MODEL})
    d = r.json()["hourly"]
    df = pd.DataFrame({"time": pd.to_datetime(d["time"])})
    for v in CENTER_VARS:
        df[v] = pd.to_numeric(pd.Series(d[v]), errors="coerce")
    df.to_csv(f, index=False, float_format="%.2f")
    print(f"ok ({len(df)} rows, cost={r.headers.get('X-RateLimit-Cost')})")
    time.sleep(SLEEP)


def fetch_grid(i):
    f = DATA / f"gfs_grid_row_{i}.csv"
    if f.exists():
        print(f"[SKIP] gfs_grid_row_{i}.csv")
        return
    lats = ",".join([f"{LAT + OFFSETS[i]:.4f}"] * 5)
    lons = ",".join([f"{LON + o:.4f}" for o in OFFSETS])
    print(f"[FETCH] GFS grid row {i + 1}/5...", end=" ", flush=True)
    r = get({"latitude": lats, "longitude": lons, "start_date": START, "end_date": END,
             "hourly": ",".join(GRID_VARS), "timezone": TZ_NAME, "models": MODEL})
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


def run(df, feats, tag):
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
    onset = (te["precip_now"] <= RAIN_MM).to_numpy()
    r = {"tag": tag, "total": auc(te["y"], p), "onset": auc(te["y"][onset], p[onset]),
         "trees": int(getattr(m, "best_iteration_", 0) or m.n_estimators_)}
    print(f"    {tag:30s} onset={r['onset']:.4f}")
    return r


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    fetch_center()
    for i in range(5):
        fetch_grid(i)

    featmod = load_module("featmod", ROOT / "02_features.py")
    spmod = load_module("spmod", ROOT / "07_spatial.py")
    SPATIAL = spmod.SPATIAL

    raw = pd.read_csv(DATA / "gfs_center.csv", parse_dates=["time"]).sort_values("time").reset_index(drop=True)
    v = raw["precipitation"].to_numpy()
    runs, i = [], 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[j + 1] == v[i]:
            j += 1
        runs.append(j - i + 1)
        i = j + 1
    runs = np.array(runs)
    print(f"\n[CHECK] GFS precip run-lengths: count={len(runs)} mean={runs.mean():.2f} len1={np.mean(runs == 1):.1%}")

    obs = pd.read_csv(DATA / "features.csv", parse_dates=["time"]).sort_values("time").reset_index(drop=True)
    obs_feats = [c for c in obs.columns if c not in ("time", "y")]
    og = pd.read_csv(DATA / "grid_5x5.csv", parse_dates=["time"]).sort_values("time").reset_index(drop=True)
    obs_sp = spmod.build_spatial(og)
    obs_sp.insert(0, "time", og["time"].to_numpy())

    core = [f for f in obs_feats if f != "wind_gusts_10m"]
    all_feats = core + SPATIAL

    def build_center(r):
        f = featmod.add_provided_features(featmod.build_features(r.copy()))
        return f.drop(columns=["y"])

    gfs0 = build_center(raw)
    shifted = raw.copy()
    shifted["precipitation"] = shifted["precipitation"].shift(6)
    gfs6 = build_center(shifted)

    frames = [pd.read_csv(DATA / f"gfs_grid_row_{i}.csv", parse_dates=["time"]).sort_values("time").reset_index(drop=True)
              for i in range(5)]
    gg = frames[0]
    for f in frames[1:]:
        gg = gg.merge(f, on="time", how="inner")
    gg = gg.sort_values("time").reset_index(drop=True)

    gg6 = gg.copy()
    for c in [c for c in gg6.columns if c.startswith("precipitation_")]:
        gg6[c] = gg6[c].shift(6)

    sp0 = spmod.build_spatial(gg)
    sp0.insert(0, "time", gg["time"].to_numpy())
    sp6 = spmod.build_spatial(gg6)
    sp6.insert(0, "time", gg6["time"].to_numpy())

    obs_now = obs[["time", "precipitation"]].rename(columns={"precipitation": "precip_now"})
    yref = obs[["time", "y"]]

    A = obs.merge(obs_sp, on="time")[["time", "y"] + core + SPATIAL]
    A["precip_now"] = A["precipitation"]
    A = A.dropna(subset=core + SPATIAL + ["y"]).reset_index(drop=True)

    C0 = gfs0.merge(sp0, on="time").merge(yref, on="time").merge(obs_now, on="time").dropna(subset=core + SPATIAL + ["y"])
    C6 = gfs6.merge(sp6, on="time").merge(yref, on="time").merge(obs_now, on="time").dropna(subset=core + SPATIAL + ["y"])

    common = sorted(set(A["time"]) & set(C0["time"]) & set(C6["time"]))
    A = A[A["time"].isin(common)].sort_values("time").reset_index(drop=True)
    C0 = C0[C0["time"].isin(common)].sort_values("time").reset_index(drop=True)
    C6 = C6[C6["time"].isin(common)].sort_values("time").reset_index(drop=True)

    r1 = run(A[["time", "y", "precip_now"] + core], core, "1. Archive point only")
    r2 = run(A, all_feats, "2. Archive point+grid")
    r3 = run(C0, all_feats, "3. GFS point+grid")
    r4 = run(C6, all_feats, "4. GFS 6h-shifted control")

    lines = [
        "=" * 80,
        "P6.8 Live Feasibility Audit (GFS Hourly Precipitation)",
        "=" * 80,
        f"Samples: {len(A)}  Features: {len(all_feats)}  Model: {MODEL}",
        f"Mean precip run-length: {runs.mean():.2f}h",
        "",
        f"  {'Model':30s}{'Total AUC':>11}{'Onset AUC':>11}{'Trees':>7}",
    ]
    for r in (r1, r2, r3, r4):
        lines.append(f"  {r['tag']:30s}{r['total']:>11.4f}{r['onset']:>11.4f}{r['trees']:>7}")
    lines.extend([
        "",
        f"  GFS vs. Archive delta (3 - 2) : {r3['onset'] - r2['onset']:+.4f}",
        f"  GFS lag-6h cost (3 - 4)       : {r3['onset'] - r4['onset']:+.4f}",
        "=" * 80,
    ])
    (OUT / "P6_gfs.txt").write_text("\n".join(lines), encoding="utf-8")
    with open(OUT / "P6_gfs.json", "w", encoding="utf-8") as fh:
        json.dump({"n": len(A), "model": MODEL, "point": r1, "obs": r2, "gfs": r3, "gfs_lag": r4,
                   "gfs_runlen": float(runs.mean())}, fh, indent=2)
    print("\n".join(lines))
    print(f"\nreport -> {OUT / 'P6_gfs.txt'}")


if __name__ == "__main__":
    main()
