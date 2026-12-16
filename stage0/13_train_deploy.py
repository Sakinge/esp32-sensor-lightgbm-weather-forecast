"""
P7 -- Train & Export Operational Next-1h LightGBM Deployment Model (`rain_v1_1h_deploy`).

Uses historical Open-Meteo `gfs_seamless` forecast features paired with archived
target labels (`features.csv`) to prevent training-serving distribution skew.
Calibration fits 2-parameter Platt scaling on a 15% stratified seasonal day sample.

Usage:
    python stage0/13_train_deploy.py

Outputs:
    models/rain_v1_1h_deploy/{model.txt, features.json, calibrator.json, meta.json}
    stage0/out/P7_deploy_report.txt
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

LAT = float(os.environ.get("RAIN_LAT", "31.2304"))
LON = float(os.environ.get("RAIN_LON", "121.4737"))

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "out"
MODELS = ROOT.parent / "models" / "rain_v1_1h_deploy"
sys.path.insert(0, str(ROOT))

import features as F  # noqa: E402

PARAMS = dict(n_estimators=3000, learning_rate=0.03, num_leaves=31,
              min_child_samples=50, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, reg_lambda=1.0, random_state=42, verbose=-1)

DATA_SOURCE = ("features: Open-Meteo historical-forecast-api / gfs_seamless, "
               "labels: Open-Meteo archive-api default (no explicit models=era5), Asia/Shanghai")

TREE_GRID = [40, 60, 80, 100, 150, 200, 300]
CV_FOLDS = [(0.40, 0.55), (0.55, 0.70), (0.70, 0.85), (0.85, 1.00)]


def auc(y: np.ndarray, s: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def select_n_trees(X: pd.DataFrame, y: np.ndarray, cut: int) -> tuple[int, dict, dict]:
    """Expanding-window 4-fold CV strictly inside training window."""
    scores: dict[int, list[float]] = {g: [] for g in TREE_GRID}
    for i, (tr_frac, va_frac) in enumerate(CV_FOLDS, 1):
        tr_end, va_end = int(cut * tr_frac), int(cut * va_frac)
        spw = (tr_end - y[:tr_end].sum()) / max(y[:tr_end].sum(), 1)
        m = LGBMClassifier(n_estimators=max(TREE_GRID), scale_pos_weight=spw,
                           **{k: v for k, v in PARAMS.items() if k != "n_estimators"})
        m.fit(X.iloc[:tr_end], y[:tr_end])
        for g in TREE_GRID:
            p = m.predict_proba(X.iloc[tr_end:va_end], num_iteration=g)[:, 1]
            scores[g].append(auc(y[tr_end:va_end], p))
        print(f"   CV fold {i}/4: train={tr_end}, val={va_end - tr_end}")
    mean_scores = {g: float(np.mean(v)) for g, v in scores.items()}
    best = max(mean_scores, key=mean_scores.get)
    return int(best), mean_scores, {g: [float(x) for x in v] for g, v in scores.items()}


def threshold_table(y: np.ndarray, p: np.ndarray, mask: np.ndarray) -> list[dict]:
    rows = []
    for thr in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
        hit = (p >= thr)[mask & (y == 1)]
        far = (p >= thr)[mask & (y == 0)]
        rows.append({
            "threshold": thr,
            "hit_rate": float(hit.mean()) if len(hit) else float("nan"),
            "false_alarm_rate": float(far.mean()) if len(far) else float("nan"),
            "alerts": int((p >= thr)[mask].sum()),
        })
    return rows


def choose_operating_point(table: list[dict], max_far: float = 0.15) -> dict:
    ok = [r for r in table if r["false_alarm_rate"] <= max_far and not np.isnan(r["hit_rate"])]
    if not ok:
        ok = [min(table, key=lambda r: r["false_alarm_rate"])]
    best = max(ok, key=lambda r: r["hit_rate"])

    lower = [r["threshold"] for r in table if r["threshold"] < best["threshold"]]
    watch_p = float(max(lower)) if lower else round(best["threshold"] / 2, 2)

    return {
        "alert_p": float(best["threshold"]),
        "watch_p": watch_p,
        "constraint": f"false_alarm_rate <= {max_far:.0%}",
        "expected_hit_rate": float(best["hit_rate"]),
        "expected_false_alarm_rate": float(best["false_alarm_rate"]),
    }


def logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def max_step(fn, n: int = 4000) -> float:
    xs = np.linspace(0.001, 0.999, n)
    ys = np.asarray([fn(x) for x in xs])
    return float(np.max(np.abs(np.diff(ys))))


def main() -> None:
    gfs = pd.read_csv(DATA / "gfs_center.csv", parse_dates=["time"]).sort_values("time").reset_index(drop=True)
    gf = F.prepare(gfs, with_label=False)[["time"] + F.FEATURES]

    obs = pd.read_csv(DATA / "features.csv", parse_dates=["time"]).sort_values("time").reset_index(drop=True)
    yref = obs[["time", "y", "precipitation"]].rename(columns={"precipitation": "precip_now"})

    df = gf.merge(yref, on="time", how="inner").dropna(subset=F.FEATURES + ["y"])
    df = df.sort_values("time").reset_index(drop=True)
    print(f"Samples: {len(df)} (pos={df['y'].mean():.2%}) {df['time'].iloc[0]} -> {df['time'].iloc[-1]}")

    n = len(df)
    cut = int(n * 0.7)
    train = df.iloc[:cut]
    test = df.iloc[cut:]
    X, y = df[F.FEATURES], df["y"].to_numpy()
    print(f"Split: train={len(train)} / test={len(test)}")

    print("1) Selecting n_estimators via expanding-window CV...")
    best_iter, cv_mean, cv_folds = select_n_trees(X, y, cut)
    print(f"   -> selected {best_iter} trees (mean val AUC={cv_mean[best_iter]:.4f})")

    days = train["time"].dt.floor("D").reset_index(drop=True)
    uniq_days = days.unique()
    rng = np.random.default_rng(42)
    cal_days = rng.choice(uniq_days, size=max(1, int(round(len(uniq_days) * 0.15))), replace=False)
    mask_cal = days.isin(cal_days).to_numpy()
    mask_fit = ~mask_cal
    y_fit = y[:cut][mask_fit]
    spw = (len(y_fit) - y_fit.sum()) / max(y_fit.sum(), 1)
    print(f"2) Calibration subset: {mask_cal.sum()} rows / {len(cal_days)} days")

    final = LGBMClassifier(n_estimators=best_iter, scale_pos_weight=spw,
                           **{k: v for k, v in PARAMS.items() if k != "n_estimators"})
    final.fit(X.iloc[:cut][mask_fit], y_fit)
    print(f"3) Retrained model on {int(mask_fit.sum())} rows")

    p_cal_raw = final.predict_proba(X.iloc[:cut][mask_cal])[:, 1]
    y_cal = y[:cut][mask_cal]

    platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
    platt.fit(logit(p_cal_raw).reshape(-1, 1), y_cal)
    platt_a = float(platt.coef_[0][0])
    platt_b = float(platt.intercept_[0])

    def platt_apply(p):
        return 1.0 / (1.0 + np.exp(-(platt_a * logit(p) + platt_b)))

    p_cal = platt_apply(p_cal_raw)
    t_cal = threshold_table(y_cal, p_cal, np.ones(len(y_cal), dtype=bool))
    op = choose_operating_point(t_cal, max_far=0.10)

    p_te_raw = final.predict_proba(test[F.FEATURES])[:, 1]
    p_te = platt_apply(p_te_raw)

    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(p_cal_raw, y_cal)
    p_te_iso = np.interp(p_te_raw, iso.X_thresholds_, iso.y_thresholds_)

    cal_step_iso = max_step(lambda v: float(np.interp(v, iso.X_thresholds_, iso.y_thresholds_)))
    cal_step_platt = max_step(lambda v: float(platt_apply(np.array([v]))[0]))

    yte = test["y"].to_numpy()
    onset = (test["precip_now"] <= F.RAIN_MM).to_numpy()
    all_mask = np.ones(len(yte), dtype=bool)
    metrics = {
        "test_auc": auc(yte, p_te_raw),
        "test_pr_auc": float(average_precision_score(yte, p_te_raw)),
        "test_brier_calibrated": float(brier_score_loss(yte, p_te)),
        "test_onset_auc": auc(yte[onset], p_te_raw[onset]),
        "test_onset_n": int(onset.sum()),
        "test_onset_pos": int(yte[onset].sum()),
        "test_prev": float(yte.mean()),
        "baseline_onset_auc_persistence": auc(yte[onset], test["precip_sum_3"].to_numpy()[onset]),
        "baseline_onset_auc_now": auc(yte[onset], test["precip_now"].to_numpy()[onset]),
        "cal_prev": float(y[:cut][mask_cal].mean()),
        "train_prev": float(y[:cut].mean()),
        "n_cal": int(mask_cal.sum()),
        "cal_days": int(len(cal_days)),
    }
    t_all = threshold_table(yte, p_te, all_mask)
    t_onset = threshold_table(yte, p_te, onset)

    MODELS.mkdir(parents=True, exist_ok=True)
    final.booster_.save_model(str(MODELS / "model.txt"))
    (MODELS / "features.json").write_text(json.dumps(F.FEATURES, indent=2), encoding="utf-8")
    (MODELS / "calibrator.json").write_text(json.dumps({
        "method": "platt",
        "a": platt_a,
        "b": platt_b,
        "note": "p_calibrated = 1 / (1 + exp(-(a*logit(p_raw) + b))), clipping p to [1e-6, 1-1e-6]",
        "legacy_isotonic_for_reference": {
            "x": [float(v) for v in iso.X_thresholds_],
            "y": [float(v) for v in iso.y_thresholds_],
            "max_step": cal_step_iso,
        },
        "max_step": cal_step_platt,
    }, indent=2), encoding="utf-8")

    feat_sha = hashlib.sha256((ROOT / "features.py").read_bytes()).hexdigest()
    meta = {
        "version": "rain_v1_1h_deploy",
        "target": "Next-1h precipitation > 0.1mm",
        "horizon_hours": 1,
        "data_source": DATA_SOURCE,
        "location": {"lat": LAT, "lon": LON},
        "train_start": str(train["time"].iloc[0]),
        "train_end": str(train["time"].iloc[-1]),
        "test_start": str(test["time"].iloc[0]),
        "test_end": str(test["time"].iloc[-1]),
        "n_train": int(mask_fit.sum()),
        "n_features": len(F.FEATURES),
        "n_trees": best_iter,
        "tree_selection": {
            "method": "expanding-window CV, 4 folds, training period only",
            "grid": TREE_GRID,
            "mean_val_auc": {str(g): round(v, 4) for g, v in cv_mean.items()},
            "fold_auc": {str(g): [round(x, 4) for x in v] for g, v in cv_folds.items()},
        },
        "scale_pos_weight": float(spw),
        "features_sha256": feat_sha,
        "metrics_holdout": metrics,
        "threshold_cal": t_cal,
        "threshold_all": t_all,
        "threshold_onset": t_onset,
        "operating_point": op,
        "operating_point_source": "calibration holdout (training period only, FAR<=10%)",
        "calibration": {
            "method": "platt",
            "a": platt_a,
            "b": platt_b,
            "max_step_platt": cal_step_platt,
            "max_step_isotonic_legacy": cal_step_iso,
            "brier_platt": float(brier_score_loss(yte, p_te)),
            "brier_isotonic_legacy": float(brier_score_loss(yte, p_te_iso)),
        },
        "trained_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "notes": [
            "Single-point 31-feature operational deployment model.",
            "Training inputs originate from Open-Meteo gfs_seamless aligned with live inference.",
            "Stratified random-day seasonal calibration split; holdout test window untouched.",
        ],
    }
    (MODELS / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    lines = [
        "=" * 68,
        "P7 Operational Model Report (GFS Forecast Inputs + Archive Labels)",
        "=" * 68,
        f"Samples: {len(df)}  Features: {len(F.FEATURES)}  Trees: {best_iter}",
        f"Holdout Total AUC: {metrics['test_auc']:.4f}  Onset AUC: {metrics['test_onset_auc']:.4f}",
        f"Holdout Brier (Platt): {metrics['test_brier_calibrated']:.4f}  Max Cal Step: {cal_step_platt:.5f}",
        f"Operating point: alert_p={op['alert_p']}  watch_p={op['watch_p']}",
        "=" * 68,
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    report = "\n".join(lines)
    (OUT / "P7_deploy_report.txt").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Exported -> {MODELS}")


if __name__ == "__main__":
    main()
