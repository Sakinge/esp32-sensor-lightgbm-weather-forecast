"""
P6.7 Causal Correction -- Isolate 6-Hour Block-Smoothing Leakage in ECMWF Archives.

ECMWF historical forecast precipitation is distributed evenly across 6-hour blocks;
shifting forecast precipitation back by 6 hours yields a causal lower bound.

Usage:
    python stage0/10_forecast_causal.py
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.metrics import roc_auc_score

RAIN_MM = 0.1
SHIFT = 6
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "out"

PARAMS = dict(n_estimators=3000, learning_rate=0.03, num_leaves=31,
              min_child_samples=50, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, reg_lambda=1.0, random_state=42, verbose=-1)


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
          eval_metric="auc",
          callbacks=[early_stopping(100, verbose=False), log_evaluation(0)])
    p = m.predict_proba(te[feats].to_numpy())[:, 1]
    onset = (te["precip_now"] <= RAIN_MM).to_numpy()
    print(f"    {tag:28s} onset={auc(te['y'][onset], p[onset]):.4f}")
    return {"tag": tag, "total": auc(te["y"], p), "onset": auc(te["y"][onset], p[onset]),
            "trees": int(getattr(m, "best_iteration_", 0) or m.n_estimators_)}


def main():
    featmod = load_module("featmod", ROOT / "02_features.py")
    spmod = load_module("spmod", ROOT / "07_spatial.py")
    SPATIAL = spmod.SPATIAL

    obs = pd.read_csv(DATA / "features.csv", parse_dates=["time"]).sort_values("time").reset_index(drop=True)
    obs_feats = [c for c in obs.columns if c not in ("time", "y")]
    obs_grid = pd.read_csv(DATA / "grid_5x5.csv", parse_dates=["time"]).sort_values("time").reset_index(drop=True)
    obs_sp = spmod.build_spatial(obs_grid)
    obs_sp.insert(0, "time", obs_grid["time"].to_numpy())

    core = [f for f in obs_feats if f != "wind_gusts_10m"]
    all_feats = core + SPATIAL

    fc_raw = pd.read_csv(DATA / "fc_center.csv", parse_dates=["time"]).sort_values("time").reset_index(drop=True)

    def build_center(raw):
        f = featmod.add_provided_features(featmod.build_features(raw.copy()))
        return f.drop(columns=["y"])

    fc0 = build_center(fc_raw)
    shifted = fc_raw.copy()
    shifted["precipitation"] = shifted["precipitation"].shift(SHIFT)
    fc6 = build_center(shifted)

    frames = [pd.read_csv(DATA / f"fc_grid_row_{i}.csv", parse_dates=["time"]).sort_values("time").reset_index(drop=True)
              for i in range(5)]
    g0 = frames[0]
    for f in frames[1:]:
        g0 = g0.merge(f, on="time", how="inner")
    g0 = g0.sort_values("time").reset_index(drop=True)

    g6 = g0.copy()
    for c in [c for c in g6.columns if c.startswith("precipitation_")]:
        g6[c] = g6[c].shift(SHIFT)

    sp0 = spmod.build_spatial(g0)
    sp0.insert(0, "time", g0["time"].to_numpy())
    sp6 = spmod.build_spatial(g6)
    sp6.insert(0, "time", g6["time"].to_numpy())

    obs_now = obs[["time", "precipitation"]].rename(columns={"precipitation": "precip_now"})
    yref = obs[["time", "y"]]

    A = obs.merge(obs_sp, on="time")[["time", "y"] + core + SPATIAL]
    A["precip_now"] = A["precipitation"]
    A = A.dropna(subset=core + SPATIAL + ["y"]).reset_index(drop=True)

    C0 = fc0.merge(sp0, on="time").merge(yref, on="time").merge(obs_now, on="time").dropna(subset=core + SPATIAL + ["y"])
    C6 = fc6.merge(sp6, on="time").merge(yref, on="time").merge(obs_now, on="time").dropna(subset=core + SPATIAL + ["y"])

    common = sorted(set(A["time"]) & set(C0["time"]) & set(C6["time"]))
    A = A[A["time"].isin(common)].sort_values("time").reset_index(drop=True)
    C0 = C0[C0["time"].isin(common)].sort_values("time").reset_index(drop=True)
    C6 = C6[C6["time"].isin(common)].sort_values("time").reset_index(drop=True)

    ra = run(A[["time", "y", "precip_now"] + core], core, "Archive point only")
    rb = run(A, all_feats, "Archive point+grid")
    rc0 = run(C0, all_feats, "ECMWF unshifted (leaky)")
    rc6 = run(C6, all_feats, "ECMWF 6h-shifted (causal)")

    lines = [
        "=" * 78,
        "P6.7 Causal Audit: ECMWF 6-Hour Block Smoothing",
        "=" * 78,
        f"Block smoothing inflation (C0 - C6): {rc0['onset'] - rc6['onset']:+.4f}",
        f"Causal deployment shift (C6 - B)   : {rc6['onset'] - rb['onset']:+.4f}",
        "=" * 78,
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "P6_forecast_causal.txt").write_text("\n".join(lines), encoding="utf-8")
    with open(OUT / "P6_forecast_causal.json", "w", encoding="utf-8") as fh:
        json.dump({"n": len(A), "point": ra, "obs": rb, "fc_raw": rc0, "fc_causal": rc6}, fh, indent=2)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
