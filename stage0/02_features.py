"""
P3 -- Causal Feature Engineering & Label Construction.

Usage:
    python stage0/02_features.py

Outputs:
    stage0/data/features.csv
    stage0/out/P3_report.txt
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIN_MM = 0.1
HORIZON = 1

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "out"

sys.path.insert(0, str(ROOT))
from features import build_features, add_provided_features  # noqa: E402


def validate(df: pd.DataFrame) -> None:
    """Validate strictly causal feature definitions and target lead shift."""
    ok = True

    def check(cond: bool, name: str, hint: str) -> None:
        nonlocal ok
        if cond:
            print(f"  [OK]   {name}")
        else:
            print(f"  [FAIL] {name} -> {hint}")
            ok = False

    print("Validating causal features:")

    v = df["td_dep"]
    want = df["temperature_2m"] - df["dew_point_2m"]
    check(v.notna().any() and np.allclose(v.dropna(), want.loc[v.dropna().index], atol=1e-6),
          "td_dep (dew-point spread)", 'temperature_2m - dew_point_2m')

    v = df["pres_d3"]
    want = df["surface_pressure"].diff(3)
    check(v.notna().sum() > len(df) * 0.9 and np.allclose(v.dropna(), want.loc[v.dropna().index], atol=1e-6),
          "pres_d3 (3h pressure tendency)", 'surface_pressure.diff(3)')

    hour = df["time"].dt.hour.to_numpy()
    ws = np.sin(2 * np.pi * hour / 24)
    wc = np.cos(2 * np.pi * hour / 24)
    check(df["hour_sin"].notna().any() and np.allclose(df["hour_sin"].to_numpy(), ws),
          "hour_sin", "sin(2*pi*hour/24)")
    check(df["hour_cos"].notna().any() and np.allclose(df["hour_cos"].to_numpy(), wc),
          "hour_cos", "cos(2*pi*hour/24)")

    y = df["y"]
    p = df["precipitation"]
    expect = (p.shift(-HORIZON) > RAIN_MM).astype(float)
    same_as_now = (p > RAIN_MM).astype(float)
    filled = y.notna().sum() > len(df) * 0.9

    if not filled:
        check(False, "y label", "Label column is empty")
    elif np.allclose(y.to_numpy(), same_as_now.to_numpy(), equal_nan=True):
        check(False, "y label", "Target leakage detected: missing shift(-horizon)")
    else:
        m = expect.notna()
        check(np.allclose(y[m].to_numpy(), expect[m].to_numpy(), equal_nan=True),
              "y label (lead +1h)", "shift(-horizon) > RAIN_MM")

    if not ok:
        sys.exit(1)
    print("All feature integrity checks passed.\n")


def find_csv() -> Path:
    files = sorted(DATA.glob("raw_*.csv"))
    if not files:
        sys.exit("Missing raw_*.csv; run python stage0/01_fetch.py first.")
    if len(files) > 1:
        print("Multiple raw CSV files found; selecting latest:")
        for f in files:
            print(f"    {f.name}")
    return files[-1]


def auc_rank(y, s) -> float:
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    n = len(s)
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    ranks = np.empty(n)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    npos = y.sum()
    nneg = n - npos
    if npos == 0 or nneg == 0:
        return float("nan")
    return (ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def report(df: pd.DataFrame, feats: list[str]) -> str:
    lines: list[str] = []
    add = lines.append

    add("=" * 64)
    add("P3 Feature Engineering Report")
    add("=" * 64)
    add(f"Valid samples  : {len(df)}")
    add(f"Feature count  : {len(feats)}")
    add(f"Positive rate  : {df['y'].mean():.2%}")
    add("")
    add("Single-Feature ROC AUC Ranking (Leakage Check):")
    add(f"  {'Feature':22s}{'AUC':>8}{'Strength':>10}   Direction")
    y = df["y"].to_numpy().astype(int)
    rows = []
    for f in feats:
        s = np.nan_to_num(df[f].to_numpy(dtype=float), nan=0.0)
        a = auc_rank(y, s)
        rows.append((abs(a - 0.5), a, f))
    rows.sort(reverse=True)
    for strength, a, f in rows:
        arrow = "higher -> wetter" if a >= 0.5 else "higher -> drier"
        flag = "  [WARN: potential leakage]" if (a > 0.99 or a < 0.01) else ""
        add(f"  {f:22s}{a:8.4f}{strength:10.3f}   {arrow}{flag}")
    add("=" * 64)
    return "\n".join(lines)


def main() -> None:
    src = find_csv()
    print(f"Loading {src.name}")
    df = pd.read_csv(src, parse_dates=["time"]).sort_values("time").reset_index(drop=True)

    df = build_features(df)
    validate(df)
    df = add_provided_features(df)

    feats = [c for c in df.columns if c not in ("time", "y")]
    before = len(df)
    df = df.dropna(subset=feats + ["y"]).reset_index(drop=True)
    print(f"Dropped incomplete rolling rows: {before} -> {len(df)}\n")

    OUT.mkdir(parents=True, exist_ok=True)
    out_csv = DATA / "features.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved {out_csv}")

    text = report(df, feats)
    (OUT / "P3_report.txt").write_text(text, encoding="utf-8")
    print(f"Report -> {OUT / 'P3_report.txt'}")


if __name__ == "__main__":
    main()
