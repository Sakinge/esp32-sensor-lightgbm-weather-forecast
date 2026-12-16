"""
P6.5 -- Robustness Validation: Chronological Splits & Precipitation-History Ablation.

Evaluates:
  1. Stability across four train/test cutoff fractions (50/50, 60/40, 70/30, 80/20).
  2. Ablation removing all lag precipitation features to measure atmospheric signal strength.

Usage:
    python stage0/04_robustness.py
"""
from __future__ import annotations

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

PRECIP_COLS = ["precipitation", "precip_sum_3", "precip_sum_6", "precip_sum_24"]

PARAMS = dict(
    n_estimators=1500,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=42,
    verbose=-1,
)


def auc(y, s) -> float:
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def fit_eval(tr, va, te, feats):
    spw = (len(tr) - tr["y"].sum()) / max(tr["y"].sum(), 1)
    m = LGBMClassifier(scale_pos_weight=spw, **PARAMS)
    m.fit(tr[feats].to_numpy(), tr["y"].to_numpy(),
          eval_set=[(va[feats].to_numpy(), va["y"].to_numpy())],
          eval_metric="auc",
          callbacks=[early_stopping(80, verbose=False), log_evaluation(0)])
    p = m.predict_proba(te[feats].to_numpy())[:, 1]
    onset = (te["precipitation"] <= RAIN_MM).to_numpy()
    base = te["precip_sum_3"].to_numpy()
    return {
        "total": auc(te["y"], p),
        "onset": auc(te["y"][onset], p[onset]),
        "base_onset": auc(te["y"][onset], base[onset]),
        "onset_n": int(onset.sum()),
        "onset_pos": int(te["y"][onset].sum()),
    }


def main() -> None:
    df = pd.read_csv(DATA / "features.csv", parse_dates=["time"]).sort_values("time").reset_index(drop=True)
    feats = [c for c in df.columns if c not in ("time", "y")]
    feats_np = [c for c in feats if c not in PRECIP_COLS]
    n = len(df)

    lines = []
    add = lines.append
    add("=" * 74)
    add("P6.5 Robustness Verification")
    add("=" * 74)
    add(f"Samples: {n}  Features: {len(feats)} (precip-history cols: {len(PRECIP_COLS)})")
    add("")

    add("-" * 74)
    add("1. Chronological Split Sensitivity (Train:Test)")
    add("-" * 74)
    add(f"  {'Split':>8}{'Test Start':>13}{'Pos Rate':>11}{'Total AUC':>11}{'Onset AUC':>11}{'Persist':>9}{'Delta':>9}")
    rows = []
    for frac in (0.5, 0.6, 0.7, 0.8):
        cut = int(n * frac)
        cut2 = int(cut * 0.85)
        tr, va, te = df.iloc[:cut2], df.iloc[cut2:cut], df.iloc[cut:]
        r = fit_eval(tr, va, te, feats)
        d = r["onset"] - r["base_onset"]
        rows.append((frac, r, d))
        add(f"  {frac:>7.0%}{str(te['time'].iloc[0])[:10]:>13}{te['y'].mean():>11.2%}"
            f"{r['total']:>11.4f}{r['onset']:>11.4f}{r['base_onset']:>9.4f}{d:>+9.4f}")
    deltas = [d for _, _, d in rows]
    add("")
    add(f"  Onset delta range: {min(deltas):+.4f} to {max(deltas):+.4f} (mean {np.mean(deltas):+.4f})")
    add("")

    add("-" * 74)
    add("2. Ablation: Removing Precipitation History Features (70/30 Split)")
    add("-" * 74)
    cut = int(n * 0.7)
    cut2 = int(cut * 0.85)
    tr, va, te = df.iloc[:cut2], df.iloc[cut2:cut], df.iloc[cut:]

    full = fit_eval(tr, va, te, feats)
    abla = fit_eval(tr, va, te, feats_np)
    add(f"  Full feature set ({len(feats):2d})       Total AUC {full['total']:.4f}   Onset AUC {full['onset']:.4f}")
    add(f"  Without precip history ({len(feats_np):2d}) Total AUC {abla['total']:.4f}   Onset AUC {abla['onset']:.4f}")
    add(f"  Delta                        {abla['total'] - full['total']:+.4f}             {abla['onset'] - full['onset']:+.4f}")
    add("")

    ok_fold = sum(1 for d in deltas if d >= 0.05)
    add("=" * 74)
    if ok_fold >= 3 and abla["onset"] > full["base_onset"] + 0.05:
        add("Verdict: ROBUST across time splits and atmospheric-only features.")
    elif ok_fold >= 3:
        add("Verdict: PARTIALLY ROBUST across splits (relies meaningfully on precip history).")
    else:
        add("Verdict: SENSITIVE to split boundaries.")
    add("=" * 74)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "P6_robustness.txt").write_text("\n".join(lines), encoding="utf-8")

    with open(OUT / "P6_robustness.json", "w", encoding="utf-8") as fh:
        json.dump(
            {"folds": [{"frac": f, **r, "delta": d} for f, r, d in rows],
             "ablation_onset": abla["onset"], "ablation_total": abla["total"],
             "full_onset": full["onset"], "full_total": full["total"],
             "base_onset": full["base_onset"]},
            fh, indent=2)

    print("\n".join(lines[-10:]))
    print(f"\nreport -> {OUT / 'P6_robustness.txt'}")


if __name__ == "__main__":
    main()
