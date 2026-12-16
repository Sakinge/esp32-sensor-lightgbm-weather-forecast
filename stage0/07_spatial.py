"""
P6.6 Step 2 -- Spatial Advection + Point Hybrid Model Evaluation.

Usage:
    python stage0/07_spatial.py

Outputs:
    stage0/out/P6_spatial.txt
    stage0/data/features_spatial.csv
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "out"
sys.path.insert(0, str(ROOT))

import features as F  # noqa: E402

RAIN_MM = F.RAIN_MM
LAT = float(os.environ.get("RAIN_LAT", str(F.LAT)))
SPATIAL = F.SPATIAL

PARAMS = dict(n_estimators=3000, learning_rate=0.03, num_leaves=31,
              min_child_samples=50, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, reg_lambda=1.0, random_state=42, verbose=-1)


def auc(y, s):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def build_spatial(g: pd.DataFrame, lat: float = LAT) -> pd.DataFrame:
    return F.build_spatial(g, lat=lat)


def run(df, feats, label):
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
    onset = (te["precipitation"] <= RAIN_MM).to_numpy()
    return {
        "label": label, "n": len(feats),
        "trees": int(getattr(m, "best_iteration_", 0) or m.n_estimators_),
        "total": auc(te["y"], p), "onset": auc(te["y"][onset], p[onset]),
        "onset_base": auc(te["y"][onset], te["precip_sum_3"].to_numpy()[onset]),
        "imp": pd.Series(m.feature_importances_, index=feats).sort_values(ascending=False),
        "p": p, "te": te, "onset_mask": onset,
    }


def main():
    print("Loading point features...")
    base = pd.read_csv(DATA / "features.csv", parse_dates=["time"]).sort_values("time")
    base_feats = [c for c in base.columns if c not in ("time", "y")]

    print("Loading 5x5 grid data...")
    g = pd.read_csv(DATA / "grid_5x5.csv", parse_dates=["time"]).sort_values("time")

    print("Computing spatial features...")
    sp = build_spatial(g.reset_index(drop=True), lat=LAT)
    sp.insert(0, "time", g["time"].to_numpy())

    df = base.merge(sp, on="time", how="inner").reset_index(drop=True)
    all_feats = base_feats + SPATIAL
    df = df.dropna(subset=all_feats + ["y"]).reset_index(drop=True)
    print(f"Merged dataset: {len(df)} rows x {len(all_feats)} features\n")

    a = run(df, base_feats, "A. Point only (31)")
    b = run(df, all_feats, "B. Point + Spatial (42)")
    c = run(df, [f for f in all_feats if f not in ("precipitation", "precip_sum_3", "precip_sum_6", "precip_sum_24")],
            "C. Spatial + Atmo (no precip lag)")

    lines = []
    add = lines.append
    add("=" * 74)
    add("P6.6 Spatial + Point Hybrid Forecast Evaluation")
    add("=" * 74)
    add(f"Samples: {len(df)}  Spatial features: {len(SPATIAL)}")
    add("")
    add(f"  {'Model':34s}{'Feats':>6}{'Trees':>7}{'Total AUC':>11}{'Onset AUC':>11}{'Persist':>9}")
    for r in (a, b, c):
        add(f"  {r['label']:34s}{r['n']:>6}{r['trees']:>7}{r['total']:>11.4f}"
            f"{r['onset']:>11.4f}{r['onset_base']:>9.4f}")
    add("")
    d = b["onset"] - a["onset"]
    add(f"Spatial onset gain (B - A): {d:+.4f}")
    add("")
    add("Spatial feature importance ranking:")
    rank = {f: i + 1 for i, f in enumerate(b["imp"].index)}
    tot = b["imp"].sum()
    for r, f, g_ in sorted((rank[f], f, b["imp"][f] / tot) for f in SPATIAL):
        add(f"  Rank {r:2d}  {f:20s} {g_:>7.2%}")
    add("=" * 74)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "P6_spatial.txt").write_text("\n".join(lines), encoding="utf-8")
    df.to_csv(DATA / "features_spatial.csv", index=False)

    with open(OUT / "P6_spatial.json", "w", encoding="utf-8") as fh:
        json.dump({
            "n": len(df), "spatial_features": SPATIAL,
            "A_onset": a["onset"], "B_onset": b["onset"], "C_onset": c["onset"],
            "A_total": a["total"], "B_total": b["total"], "C_total": c["total"],
            "delta_onset": d, "onset_base": a["onset_base"],
            "spatial_ranks": {f: rank[f] for f in SPATIAL},
        }, fh, indent=2)

    print("\n".join(lines))
    print(f"\nreport -> {OUT / 'P6_spatial.txt'}")


if __name__ == "__main__":
    main()
