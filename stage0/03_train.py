"""
P4-P6 -- Chronological Training, Baselines, Calibration & Evaluation.

Usage:
    python stage0/03_train.py

Outputs:
    stage0/out/P4_report.txt
    stage0/out/P4_fig.png
    stage0/out/P4_result.json
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RAIN_MM = 0.1
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "out"

TRAIN_FRAC = 0.70
VAL_FRAC = 0.15


def load() -> tuple[pd.DataFrame, list[str]]:
    f = DATA / "features.csv"
    if not f.exists():
        raise SystemExit("Missing features.csv; run python stage0/02_features.py first.")
    df = pd.read_csv(f, parse_dates=["time"]).sort_values("time").reset_index(drop=True)
    feats = [c for c in df.columns if c not in ("time", "y")]
    return df, feats


def auc_safe(y, s) -> float:
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def main() -> None:
    df, feats = load()
    n = len(df)

    cut = int(n * TRAIN_FRAC)
    cut2 = int(cut * (1 - VAL_FRAC))
    tr, va, te = df.iloc[:cut2], df.iloc[cut2:cut], df.iloc[cut:]
    Xtr, ytr = tr[feats].to_numpy(), tr["y"].to_numpy()
    Xva, yva = va[feats].to_numpy(), va["y"].to_numpy()
    Xte, yte = te[feats].to_numpy(), te["y"].to_numpy()

    now_raining_te = (te["precipitation"] > RAIN_MM).to_numpy()
    onset = ~now_raining_te

    lines: list[str] = []
    add = lines.append
    add("=" * 68)
    add("Stage 0 Evaluation Report: Next-Hour Precipitation Forecast")
    add("=" * 68)
    add(f"Total samples   : {n}")
    add(f"Train split     : {tr['time'].iloc[0]} -> {tr['time'].iloc[-1]} ({len(tr)} rows)")
    add(f"Validation split: {va['time'].iloc[0]} -> {va['time'].iloc[-1]} ({len(va)} rows)")
    add(f"Holdout test    : {te['time'].iloc[0]} -> {te['time'].iloc[-1]} ({len(te)} rows)")
    add(f"Features        : {len(feats)}")
    add(f"Train pos rate  : {ytr.mean():.2%}")
    add(f"Test pos rate   : {yte.mean():.2%}")
    add(f"Dry-now hours   : {onset.sum()} ({onset.mean():.1%})")
    add("")

    p_climate = np.full(len(yte), ytr.mean())
    p_persist = te["precipitation"].to_numpy(dtype=float)
    p_persist3 = te["precip_sum_3"].to_numpy(dtype=float)

    add("-" * 68)
    add("1. Baselines")
    add("-" * 68)
    add(f"  {'Model':34s}{'Total AUC':>11}{'Onset AUC':>12}")
    add(f"  {'Climatology (constant)':34s}{auc_safe(yte, p_climate):>11.4f}{auc_safe(yte[onset], p_climate[onset]):>12.4f}")
    add(f"  {'Persistence (current precip)':34s}{auc_safe(yte, p_persist):>11.4f}{auc_safe(yte[onset], p_persist[onset]):>12.4f}")
    add(f"  {'Persistence (past 3h sum)':34s}{auc_safe(yte, p_persist3):>11.4f}{auc_safe(yte[onset], p_persist3[onset]):>12.4f}")
    add("")

    lr = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=3000, random_state=42),
    )
    lr.fit(Xtr, ytr)
    p_lr_va = lr.predict_proba(Xva)[:, 1]
    p_lr = lr.predict_proba(Xte)[:, 1]

    spw = (len(ytr) - ytr.sum()) / max(ytr.sum(), 1)
    gbm = LGBMClassifier(
        n_estimators=3000,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        scale_pos_weight=spw,
        random_state=42,
        verbose=-1,
    )
    gbm.fit(
        Xtr, ytr,
        eval_set=[(Xva, yva)],
        eval_metric="auc",
        callbacks=[early_stopping(100, verbose=False), log_evaluation(0)],
    )
    p_gbm_va = gbm.predict_proba(Xva)[:, 1]
    p_gbm = gbm.predict_proba(Xte)[:, 1]

    def calib(p_va, p_te):
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(p_va, yva)
        return iso.predict(p_te)

    p_lr_c = calib(p_lr_va, p_lr)
    p_gbm_c = calib(p_gbm_va, p_gbm)

    add("-" * 68)
    add("2. Model Results")
    add("-" * 68)
    add(f"  {'Model':28s}{'Total AUC':>10}{'Onset AUC':>11}{'PR-AUC':>9}{'Brier':>9}")
    for name, p, pc in [
        ("LogisticRegression (balanced)", p_lr, p_lr_c),
        ("LightGBM (scale_pos)", p_gbm, p_gbm_c),
    ]:
        add(f"  {name:28s}{auc_safe(yte, p):>10.4f}{auc_safe(yte[onset], p[onset]):>11.4f}"
            f"{average_precision_score(yte, p):>9.4f}{brier_score_loss(yte, pc):>9.4f}")
    add("")

    base_onset = auc_safe(yte[onset], p_persist3[onset])
    gbm_onset = auc_safe(yte[onset], p_gbm[onset])
    delta = gbm_onset - base_onset
    npos = int(yte[onset].sum())
    se = float(np.sqrt(max(gbm_onset * (1 - gbm_onset), 1e-9) / max(npos, 1)))

    add("-" * 68)
    add("3. Onset Subset (Dry Now -> Rain +1h)")
    add("-" * 68)
    add(f"  Dry-now hours   : {onset.sum()} (positives: {npos}, {yte[onset].mean():.2%})")
    add(f"  Persistence 3h  : {base_onset:.4f}")
    add(f"  LightGBM        : {gbm_onset:.4f} ({delta:+.4f}, SE +/-{se:.3f})")
    add("")

    add("-" * 68)
    add("4. Threshold Operating Points")
    add("-" * 68)
    add(f"  {'Thr':>6}{'Hit Rate':>10}{'FAR':>10}{'F1':>8}{'Alerts':>10}")
    for th in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
        pred = p_gbm_c >= th
        tp = int((pred & (yte == 1)).sum())
        fp = int((pred & (yte == 0)).sum())
        fn = int((~pred & (yte == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if prec and rec and not np.isnan(prec) else float("nan")
        add(f"  {th:>6.1f}{rec:>10.1%}{1 - prec:>10.1%}{f1:>8.3f}{int(pred.sum()):>10d}")
    add("")

    imp = pd.Series(gbm.feature_importances_, index=feats).sort_values(ascending=False)
    add("-" * 68)
    add("5. Top 12 Features (LightGBM Split Count)")
    add("-" * 68)
    total = imp.sum()
    for k, v in imp.head(12).items():
        add(f"  {k:24s}{v / total:>8.1%}")
    add("")

    season = te["time"].dt.month.map(
        {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
         6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}
    )
    add("-" * 68)
    add("6. Seasonal Stability")
    add("-" * 68)
    add(f"  {'Season':>8}{'N':>8}{'Pos%':>8}{'LGBM AUC':>11}{'Persist AUC':>13}")
    for s in ["Spring", "Summer", "Autumn", "Winter"]:
        m = (season == s).to_numpy()
        if m.sum() == 0:
            continue
        add(f"  {s:>8}{int(m.sum()):>8d}{yte[m].mean():>8.1%}"
            f"{auc_safe(yte[m], p_gbm[m]):>11.4f}{auc_safe(yte[m], p_persist3[m]):>13.4f}")
    add("")

    total_persist = auc_safe(yte, p_persist3)
    total_gbm = auc_safe(yte, p_gbm)
    if delta >= 0.05:
        verdict = "PASS: Onset gain >= +0.05 over persistence baseline."
    elif delta >= 0.02:
        verdict = "MARGINAL: Onset gain +0.02 to +0.05."
    else:
        verdict = "FAIL: No material gain over persistence baseline."

    add("=" * 68)
    add(f"Decision Gate: {verdict}")
    add("=" * 68)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "P4_report.txt").write_text("\n".join(lines), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    top = imp.head(15)[::-1]
    axes[0].barh(top.index, top.values, color="#4C78A8")
    axes[0].set_title("LightGBM feature importance")
    axes[0].tick_params(labelsize=9)

    bins = np.linspace(0, 1, 11)
    idx = np.digitize(p_gbm_c, bins) - 1
    xs, ys = [], []
    for b in range(10):
        m = idx == b
        if m.sum() >= 30:
            xs.append(p_gbm_c[m].mean())
            ys.append(yte[m].mean())
    axes[1].plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    axes[1].plot(xs, ys, "o-", color="#E45756", label="LightGBM (calibrated)")
    axes[1].set_xlabel("predicted probability")
    axes[1].set_ylabel("observed frequency")
    axes[1].set_title("Reliability curve")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "P4_fig.png", dpi=110)
    plt.close(fig)

    with open(OUT / "P4_result.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "n": int(n), "features": len(feats),
                "train_pos_rate": float(ytr.mean()), "test_pos_rate": float(yte.mean()),
                "baseline_persist_total": float(total_persist),
                "baseline_persist_onset": float(base_onset),
                "lr_total": float(auc_safe(yte, p_lr)),
                "lr_onset": float(auc_safe(yte[onset], p_lr[onset])),
                "gbm_total": float(total_gbm),
                "gbm_onset": float(gbm_onset),
                "delta_onset": float(delta),
                "onset_n_pos": int(npos),
                "onset_se": float(se),
                "brier_gbm_calibrated": float(brier_score_loss(yte, p_gbm_c)),
                "best_iteration": int(getattr(gbm, "best_iteration_", 0) or 0),
                "verdict": verdict,
            },
            fh,
            indent=2,
        )

    print(f"samples={n}  features={len(feats)}")
    print(f"persist_total = {total_persist:.4f}   gbm_total = {total_gbm:.4f}")
    print(f"persist_onset = {base_onset:.4f}   gbm_onset = {gbm_onset:.4f}   delta = {delta:+.4f}")
    print(f"report -> {OUT / 'P4_report.txt'}")


if __name__ == "__main__":
    main()
