"""
Feature Expansion Probe -- Evaluate 18 Additional Single-Point Feature Candidates.

Tests whether adding volatility, acceleration, dry-spell duration, lifted
condensation level, and 72h rolling features materially improves onset AUC over
the baseline 31-feature set.

Usage:
    python stage0/05_feature_probe.py
"""
from __future__ import annotations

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


def auc(y, s):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def hours_since(flag: np.ndarray) -> np.ndarray:
    """Hours elapsed since last event (0 when occurring now)."""
    out = np.zeros(len(flag))
    c = 0
    for i in range(len(flag)):
        c = 0 if flag[i] else c + 1
        out[i] = c
    return out


def add_extra(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    new = []
    p = df["precipitation"]
    pres = df["surface_pressure"]
    rh = df["relative_humidity_2m"]
    temp = df["temperature_2m"]
    cloud = df["cloud_cover"]
    td = df["temperature_2m"] - df["dew_point_2m"]

    def put(name, series):
        df[name] = series
        new.append(name)

    put("pres_std_6", pres.rolling(6).std())
    put("pres_std_24", pres.rolling(24).std())
    put("rh_std_6", rh.rolling(6).std())
    put("cloud_std_6", cloud.rolling(6).std())
    put("rh_max_6", rh.rolling(6).max())
    put("rh_min_6", rh.rolling(6).min())
    put("temp_max_6", temp.rolling(6).max())
    put("temp_min_6", temp.rolling(6).min())

    put("pres_accel", pres.diff(1).diff(1))
    put("rh_accel", rh.diff(1).diff(1))
    put("td_accel", td.diff(1).diff(1))

    put("hours_since_rain", hours_since((p > RAIN_MM).to_numpy()))
    put("hours_since_heavy", hours_since((p > 1.0).to_numpy()))

    put("lcl", 125.0 * td)
    put("ventilation", df["wind_speed_10m"] / (td.abs() + 1.0))
    put("rh_cloud", rh * cloud / 100.0)

    put("precip_sum_72", p.rolling(72).sum())
    put("wet_hours_24", (p > RAIN_MM).rolling(24).sum())

    return df, new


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
        "label": label,
        "n_feat": len(feats),
        "trees": int(getattr(m, "best_iteration_", 0) or m.n_estimators_),
        "total": auc(te["y"], p),
        "onset": auc(te["y"][onset], p[onset]),
        "imp": pd.Series(m.feature_importances_, index=feats).sort_values(ascending=False),
    }


def main():
    df = pd.read_csv(DATA / "features.csv", parse_dates=["time"]).sort_values("time").reset_index(drop=True)
    base_feats = [c for c in df.columns if c not in ("time", "y")]

    df2, new_feats = add_extra(df.copy())
    all_feats = base_feats + new_feats
    df2 = df2.dropna(subset=all_feats + ["y"]).reset_index(drop=True)

    a = run(df2, base_feats, "31 baseline features")
    b = run(df2, all_feats, "49 features (+18 candidates)")

    lines = []
    add = lines.append
    add("=" * 70)
    add("Single-Point Feature Expansion Probe")
    add("=" * 70)
    add(f"Samples: {len(df2)}")
    add("")
    add(f"  {'Feature Set':28s}{'Count':>7}{'Trees':>7}{'Total AUC':>11}{'Onset AUC':>11}")
    for r in (a, b):
        add(f"  {r['label']:28s}{r['n_feat']:>7}{r['trees']:>7}{r['total']:>11.4f}{r['onset']:>11.4f}")
    d_total = b["total"] - a["total"]
    d_onset = b["onset"] - a["onset"]
    add(f"  {'Delta':28s}{18:>7}{'':>7}{d_total:>+11.4f}{d_onset:>+11.4f}")
    add("")
    add("Candidate features entering Top 25 by importance:")
    rank = {f: i + 1 for i, f in enumerate(b["imp"].index)}
    total_gain = b["imp"].sum()
    rows = sorted((rank[f], f, b["imp"][f] / total_gain) for f in new_feats if rank.get(f, 999) <= 25)
    for r, f, g in rows:
        add(f"  Rank {r:2d}  {f:20s} {g:>7.2%}")
    if not rows:
        add("  (none)")
    add("")
    if d_onset >= 0.02:
        add(f"Conclusion: Meaningful gain (+{d_onset:.4f}); keep expanding point features.")
    else:
        add(f"Conclusion: Diminishing returns ({d_onset:+.4f}); move to 5x5 spatial grid features.")
    add("=" * 70)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "P6_feature_probe.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nreport -> {OUT / 'P6_feature_probe.txt'}")


if __name__ == "__main__":
    main()
