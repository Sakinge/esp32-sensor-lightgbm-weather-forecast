"""
P6.7 Analysis -- Fair Comparison Between Reanalysis and ECMWF Forecasts.

Controls for missing `wind_gusts_10m` in historical forecast archives and evaluates
all three feature configurations on identical aligned timestamps.

Usage:
    python stage0/09_online_eval.py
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
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "out"

PARAMS = dict(n_estimators=3000, learning_rate=0.03, num_leaves=31,
              min_child_samples=50, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, reg_lambda=1.0, random_state=42, verbose=-1)


def load_module(name: str, path: Path):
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
          eval_metric="auc",
          callbacks=[early_stopping(100, verbose=False), log_evaluation(0)])
    p = m.predict_proba(te[feats].to_numpy())[:, 1]
    onset = (te["precip_now"] <= RAIN_MM).to_numpy()
    return {"total": auc(te["y"], p), "onset": auc(te["y"][onset], p[onset]),
            "trees": int(getattr(m, "best_iteration_", 0) or m.n_estimators_),
            "n": len(feats)}


def main():
    featmod = load_module("featmod", ROOT / "02_features.py")
    spmod = load_module("spmod", ROOT / "07_spatial.py")
    SPATIAL = spmod.SPATIAL

    obs = pd.read_csv(DATA / "features.csv", parse_dates=["time"]).sort_values("time").reset_index(drop=True)
    obs_feats = [c for c in obs.columns if c not in ("time", "y")]
    obs_grid = pd.read_csv(DATA / "grid_5x5.csv", parse_dates=["time"]).sort_values("time").reset_index(drop=True)
    obs_sp = spmod.build_spatial(obs_grid)
    obs_sp.insert(0, "time", obs_grid["time"].to_numpy())

    fc_raw = pd.read_csv(DATA / "fc_center.csv", parse_dates=["time"]).sort_values("time").reset_index(drop=True)
    fc_feat = featmod.add_provided_features(featmod.build_features(fc_raw.copy())).drop(columns=["y"])

    frames = [pd.read_csv(DATA / f"fc_grid_row_{i}.csv", parse_dates=["time"]).sort_values("time").reset_index(drop=True)
              for i in range(5)]
    fc_grid = frames[0]
    for f in frames[1:]:
        fc_grid = fc_grid.merge(f, on="time", how="inner")
    fc_sp = spmod.build_spatial(fc_grid)
    fc_sp.insert(0, "time", fc_grid["time"].to_numpy())

    core = [f for f in obs_feats if f != "wind_gusts_10m"]
    all_feats = core + SPATIAL
    obs_now = obs[["time", "precipitation"]].rename(columns={"precipitation": "precip_now"})

    A = obs.merge(obs_sp, on="time")[["time", "y"] + core + SPATIAL]
    A["precip_now"] = A["precipitation"]
    A = A.dropna(subset=core + SPATIAL + ["y"]).reset_index(drop=True)

    C = fc_feat.merge(fc_sp, on="time").merge(obs[["time", "y"]], on="time").merge(obs_now, on="time")
    C = C.dropna(subset=core + SPATIAL + ["y"]).reset_index(drop=True)

    common = sorted(set(A["time"]) & set(C["time"]))
    A = A[A["time"].isin(common)].sort_values("time").reset_index(drop=True)
    C = C[C["time"].isin(common)].sort_values("time").reset_index(drop=True)

    r_pt = run(A[["time", "y", "precip_now"] + core], core)
    r_obs = run(A, all_feats)
    r_fc = run(C, all_feats)

    loss = r_fc["onset"] - r_obs["onset"]
    lines = [
        "=" * 78,
        "P6.7 Fair Comparison: Reanalysis vs. ECMWF Forecast",
        "=" * 78,
        f"Samples: {len(A)}  Features: {len(all_feats)}",
        f"  1. Archive point only  : Total={r_pt['total']:.4f}  Onset={r_pt['onset']:.4f}",
        f"  2. Archive + spatial   : Total={r_obs['total']:.4f}  Onset={r_obs['onset']:.4f}",
        f"  3. Forecast + spatial  : Total={r_fc['total']:.4f}  Onset={r_fc['onset']:.4f}",
        f"  Shift loss (3 - 2)     : {loss:+.4f}",
        "=" * 78,
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "P6_forecast.txt").write_text("\n".join(lines), encoding="utf-8")
    with open(OUT / "P6_forecast.json", "w", encoding="utf-8") as fh:
        json.dump({"n": len(A), "point_onset": r_pt["onset"],
                   "obs_onset": r_obs["onset"], "fc_onset": r_fc["onset"], "loss": loss}, fh, indent=2)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
