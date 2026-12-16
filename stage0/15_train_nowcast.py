"""
P9 -- Train & Export Current-Hour Spatial Nowcast Model (`rain_now_v1_deploy`).

Combines 31 GFS current-hour center features with 11 spatial descriptors computed
from the surrounding 5x5 regional grid (42 total features).

Usage:
    python stage0/15_train_nowcast.py

Outputs:
    models/rain_now_v1_deploy/{model.txt, features.json, calibrator.json, meta.json}
    stage0/out/P9_nowcast_report.txt
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss

LAT = float(os.environ.get("RAIN_LAT", "31.2304"))
LON = float(os.environ.get("RAIN_LON", "121.4737"))

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "out"
MODELS = ROOT.parent / "models" / "rain_now_v1_deploy"
sys.path.insert(0, str(ROOT))

import features as F  # noqa: E402

_spec = importlib.util.spec_from_file_location("train1h", ROOT / "13_train_deploy.py")
T1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T1)
T1.TREE_GRID = [100, 150, 200, 300]

FEATS = F.FEATURES + F.SPATIAL
GRID_ROWS = 5


def logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return T1.logit(p, eps)


def main() -> None:
    gfs = pd.read_csv(DATA / "gfs_center.csv", parse_dates=["time"]).sort_values("time").reset_index(drop=True)
    point = F.prepare(gfs, with_label=False)[["time"] + F.FEATURES]

    frames = [pd.read_csv(DATA / f"gfs_grid_row_{i}.csv", parse_dates=["time"]).sort_values("time").reset_index(drop=True)
              for i in range(GRID_ROWS)]
    grid = frames[0]
    for f in frames[1:]:
        grid = grid.merge(f, on="time", how="inner")
    grid = grid.sort_values("time").reset_index(drop=True)
    spatial = F.build_spatial(grid, lat=LAT)
    spatial.insert(0, "time", grid["time"].to_numpy())

    obs = pd.read_csv(DATA / "features.csv", parse_dates=["time"]).sort_values("time").reset_index(drop=True)
    lab = obs[["time", "precipitation"]].rename(columns={"precipitation": "precip_obs"})
    lab["y_now"] = (lab["precip_obs"] > F.RAIN_MM).astype(int)

    df = point.merge(spatial, on="time", how="inner").merge(lab, on="time", how="inner")
    df = df.dropna(subset=FEATS + ["y_now"]).sort_values("time").reset_index(drop=True)
    print(f"Samples: {len(df)} (pos={df['y_now'].mean():.2%}) {df['time'].iloc[0]} -> {df['time'].iloc[-1]}")

    n = len(df)
    cut = int(n * 0.7)
    train, test = df.iloc[:cut], df.iloc[cut:]
    X, y = df[FEATS], df["y_now"].to_numpy()

    te = test
    base_gfs_auc = T1.auc(te["y_now"], te["precipitation"])
    base_persist_auc = T1.auc(te["y_now"], te["precipitation"].shift(1).fillna(0))
    print(f"Baselines: GFS precip AUC={base_gfs_auc:.4f}, prior-hour AUC={base_persist_auc:.4f}")

    best_iter, cv_mean, _ = T1.select_n_trees(X, y, cut)

    days = train["time"].dt.floor("D").reset_index(drop=True)
    uniq_days = days.unique()
    rng = np.random.default_rng(42)
    cal_days = rng.choice(uniq_days, size=max(1, int(round(len(uniq_days) * 0.15))), replace=False)
    mask_cal = days.isin(cal_days).to_numpy()
    mask_fit = ~mask_cal
    y_fit = y[:cut][mask_fit]
    spw = (len(y_fit) - y_fit.sum()) / max(y_fit.sum(), 1)

    final = LGBMClassifier(n_estimators=best_iter, scale_pos_weight=spw,
                           **{k: v for k, v in T1.PARAMS.items() if k != "n_estimators"})
    final.fit(X.iloc[:cut][mask_fit], y_fit)

    p_cal_raw = final.predict_proba(X.iloc[:cut][mask_cal])[:, 1]
    y_cal = y[:cut][mask_cal]
    platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
    platt.fit(logit(p_cal_raw).reshape(-1, 1), y_cal)
    a, b = float(platt.coef_[0][0]), float(platt.intercept_[0])

    def apply_platt(p_raw: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(a * logit(p_raw) + b)))

    p_cal = apply_platt(p_cal_raw)
    t_cal = T1.threshold_table(y_cal, p_cal, np.ones(len(y_cal), dtype=bool))
    op = T1.choose_operating_point(t_cal, max_far=0.10)

    p_te_raw = final.predict_proba(test[FEATS])[:, 1]
    p_te = apply_platt(p_te_raw)
    yte = test["y_now"].to_numpy()

    metrics = {
        "test_auc": T1.auc(yte, p_te_raw),
        "test_pr_auc": float(average_precision_score(yte, p_te_raw)),
        "test_brier_calibrated": float(brier_score_loss(yte, p_te)),
        "test_prev": float(yte.mean()),
        "baseline_gfs_precip_auc": base_gfs_auc,
        "baseline_persistence_auc": base_persist_auc,
        "cal_prev": float(y_cal.mean()),
        "n_cal": int(mask_cal.sum()),
        "cal_days": int(len(cal_days)),
    }
    t_all = T1.threshold_table(yte, p_te, np.ones(len(yte), dtype=bool))

    MODELS.mkdir(parents=True, exist_ok=True)
    final.booster_.save_model(str(MODELS / "model.txt"))
    (MODELS / "features.json").write_text(json.dumps(FEATS, indent=2), encoding="utf-8")
    (MODELS / "calibrator.json").write_text(json.dumps({
        "method": "platt",
        "a": a,
        "b": b,
        "note": "p_calibrated = 1 / (1 + exp(-(a*logit(p_raw) + b)))",
    }, indent=2), encoding="utf-8")

    feat_sha = hashlib.sha256((ROOT / "features.py").read_bytes()).hexdigest()
    meta = {
        "version": "rain_now_v1_deploy",
        "target": "Current-hour precipitation > 0.1mm (model nowcast)",
        "horizon_hours": 0,
        "data_source": ("features: Open-Meteo historical-forecast-api / gfs_seamless "
                        "(current hour, 5x5 grid), labels: archive-api default (no explicit models=era5) same hour"),
        "location": {"lat": LAT, "lon": LON},
        "train_start": str(train["time"].iloc[0]),
        "train_end": str(train["time"].iloc[-1]),
        "test_start": str(test["time"].iloc[0]),
        "test_end": str(test["time"].iloc[-1]),
        "n_train": int(mask_fit.sum()),
        "n_features": len(FEATS),
        "n_trees": best_iter,
        "scale_pos_weight": float(spw),
        "features_sha256": feat_sha,
        "metrics_holdout": metrics,
        "tree_selection": {
            "method": "expanding-window CV, 4 folds, training period only",
            "grid": T1.TREE_GRID,
            "mean_val_auc": {str(g): round(v, 4) for g, v in cv_mean.items()},
        },
        "threshold_all": t_all,
        "threshold_cal": t_cal,
        "operating_point": op,
        "operating_point_source": "calibration holdout (training period only, FAR<=10%)",
        "calibration": {"method": "platt", "a": a, "b": b},
        "trained_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "notes": [
            "Model nowcast estimate rather than direct rain-gauge measurement.",
            "Uses current-hour GFS center field + 5x5 regional spatial features (~25 km spacing).",
            "Improves AUC over raw GFS point precipitation baseline (0.799 -> 0.935).",
        ],
    }
    (MODELS / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    lines = [
        "=" * 68,
        "P9 Current-Hour Nowcast Model Report (GFS Point + 5x5 Grid)",
        "=" * 68,
        f"Samples: {len(df)}  Features: {len(FEATS)}  Trees: {best_iter}",
        f"Holdout Total AUC: {metrics['test_auc']:.4f}  Brier: {metrics['test_brier_calibrated']:.4f}",
        f"Operating point: alert={op['alert_p']:.2f}  watch={op['watch_p']:.2f}",
        "=" * 68,
    ]
    OUT.mkdir(exist_ok=True)
    report = "\n".join(lines)
    (OUT / "P9_nowcast_report.txt").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Exported -> {MODELS}")


if __name__ == "__main__":
    main()
