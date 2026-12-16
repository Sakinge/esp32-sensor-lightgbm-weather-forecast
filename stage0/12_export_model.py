"""
P7 (Offline Baseline Export) -- Export Archived Reanalysis LightGBM Artifacts.

Note: `13_train_deploy.py` exports the operational GFS-aligned deployment model
(`models/rain_v1_1h_deploy`). This script exports the archive baseline to
`models/rain_v1_1h/` for historical reference.

Usage:
    python stage0/12_export_model.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

RAIN_MM = 0.1
LAT = float(os.environ.get("RAIN_LAT", "31.2304"))
LON = float(os.environ.get("RAIN_LON", "121.4737"))
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT.parent / "models" / "rain_v1_1h"

PARAMS = dict(n_estimators=3000, learning_rate=0.03, num_leaves=31,
              min_child_samples=50, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, reg_lambda=1.0, random_state=42, verbose=-1)

DATA_SOURCE = "Open-Meteo archive-api reanalysis baseline"


def main() -> None:
    df = pd.read_csv(DATA / "features.csv", parse_dates=["time"]).sort_values("time").reset_index(drop=True)
    feats = [c for c in df.columns if c not in ("time", "y")]
    n = len(df)
    cut = int(n * 0.7)
    cut2 = int(cut * 0.85)

    tr, va, te = df.iloc[:cut2], df.iloc[cut2:cut], df.iloc[cut:]
    Xtr, ytr = tr[feats].to_numpy(), tr["y"].to_numpy()
    Xva, yva = va[feats].to_numpy(), va["y"].to_numpy()
    Xte, yte = te[feats].to_numpy(), te["y"].to_numpy()

    spw = (len(ytr) - ytr.sum()) / max(ytr.sum(), 1)
    probe = LGBMClassifier(scale_pos_weight=spw, **PARAMS)
    probe.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="auc",
              callbacks=[early_stopping(100, verbose=False), log_evaluation(0)])
    best_iter = int(getattr(probe, "best_iteration_", 0) or 200)
    print(f"1) Early stopping tree count: {best_iter}")

    Xall = np.vstack([Xtr, Xva])
    yall = np.concatenate([ytr, yva])
    spw_all = (len(yall) - yall.sum()) / max(yall.sum(), 1)
    Xall_df = pd.DataFrame(Xall, columns=feats)
    final = LGBMClassifier(n_estimators=best_iter, scale_pos_weight=spw_all,
                           **{k: v for k, v in PARAMS.items() if k != "n_estimators"})
    final.fit(Xall_df, yall)
    print(f"2) Retrained on {len(yall)} rows x {len(feats)} features")

    p_raw_te = final.predict_proba(Xte)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(p_raw_te, yte)
    p_cal_te = iso.predict(p_raw_te)

    onset = (te["precipitation"].to_numpy() <= RAIN_MM)
    metrics = {
        "test_auc": float(roc_auc_score(yte, p_raw_te)),
        "test_pr_auc": float(average_precision_score(yte, p_raw_te)),
        "test_brier_calibrated": float(brier_score_loss(yte, p_cal_te)),
        "test_onset_auc": float(roc_auc_score(yte[onset], p_raw_te[onset])),
        "test_onset_n": int(onset.sum()),
    }
    print(f"3) Holdout: AUC={metrics['test_auc']:.4f}  onset={metrics['test_onset_auc']:.4f}")

    MODELS.mkdir(parents=True, exist_ok=True)
    final.booster_.save_model(str(MODELS / "model.txt"))
    (MODELS / "features.json").write_text(json.dumps(feats, indent=2), encoding="utf-8")
    (MODELS / "calibrator.json").write_text(json.dumps({
        "method": "isotonic",
        "x": [float(v) for v in iso.X_thresholds_],
        "y": [float(v) for v in iso.y_thresholds_],
        "note": "p_calibrated = np.interp(p_raw, x, y)",
    }, indent=2), encoding="utf-8")
    (MODELS / "meta.json").write_text(json.dumps({
        "version": "rain_v1_1h",
        "target": "Next-1h precipitation > 0.1 mm",
        "horizon_hours": 1,
        "data_source": DATA_SOURCE,
        "location": {"lat": LAT, "lon": LON},
        "train_start": str(df["time"].iloc[0]),
        "train_end": str(df["time"].iloc[cut - 1]),
        "n_train": int(len(yall)),
        "n_features": len(feats),
        "n_trees": best_iter,
        "scale_pos_weight": float(spw_all),
        "metrics_holdout": metrics,
        "trained_at": pd.Timestamp.now().isoformat(timespec="seconds"),
    }, indent=2), encoding="utf-8")

    print(f"\nExported -> {MODELS}")


if __name__ == "__main__":
    main()
