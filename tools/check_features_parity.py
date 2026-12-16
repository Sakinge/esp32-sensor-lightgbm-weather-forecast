"""
Feature Parity Check: verify stage0/features.py matches exported model schemas
and reproduces offline training CSVs without numerical drift.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
STAGE0 = ROOT / "stage0"
DATA = STAGE0 / "data"
sys.path.insert(0, str(STAGE0))

import features as F  # noqa: E402


def main() -> int:
    ok = True

    # 1. Verify feature column names and exact order match exported model artifacts
    feat_path = ROOT / "models" / "rain_v1_1h_deploy" / "features.json"
    exported = json.loads(feat_path.read_text(encoding="utf-8"))
    same = exported == F.FEATURES
    print(f"[{'OK' if same else 'FAIL'}] FEATURES matches {feat_path.parent.name} ({len(F.FEATURES)} cols)")
    if not same:
        print("      only-exported:", [c for c in exported if c not in F.FEATURES])
        print("      only-shared  :", [c for c in F.FEATURES if c not in exported])
        ok = False

    if not DATA.exists() or not list(DATA.glob("raw_*.csv")):
        print("[INFO] stage0/data/ CSV datasets not present; skipping offline CSV replay checks.")
        return 0 if ok else 1

    # 2. Recompute from raw CSV and check numerical parity with features.csv
    raw = sorted(DATA.glob("raw_*.csv"))[-1]
    obs = pd.read_csv(raw, parse_dates=["time"]).sort_values("time").reset_index(drop=True)
    built = F.prepare(obs).dropna(subset=F.FEATURES + ["y"]).reset_index(drop=True)

    ref = pd.read_csv(DATA / "features.csv", parse_dates=["time"]).sort_values("time").reset_index(drop=True)
    merged = ref.merge(built, on="time", suffixes=("_ref", "_new"))
    print(f"\nRaw rows {len(obs)} -> built {len(built)}; aligned with features.csv: {len(merged)}")

    worst = 0.0
    bad_cols = []
    for c in F.FEATURES:
        a = merged[f"{c}_ref"].to_numpy(float)
        b = merged[f"{c}_new"].to_numpy(float)
        d = np.nanmax(np.abs(a - b)) if len(a) else 0.0
        worst = max(worst, float(d))
        if not np.allclose(a, b, rtol=0, atol=1e-6, equal_nan=True):
            bad_cols.append((c, float(d)))
    print(f"[{'OK' if not bad_cols else 'FAIL'}] features.csv replay: max abs diff = {worst:.2e}")
    for c, d in bad_cols[:8]:
        print(f"      {c}: {d:.3e}")
    ok = ok and not bad_cols

    # 3. Validate GFS center forecast sanity ranges
    gfs_path = DATA / "gfs_center.csv"
    if gfs_path.exists():
        gfs = pd.read_csv(gfs_path, parse_dates=["time"]).sort_values("time").reset_index(drop=True)
        gf = F.prepare(gfs).dropna(subset=F.FEATURES).reset_index(drop=True)
        nan_cols = [c for c in F.FEATURES if gf[c].isna().any()]
        print(f"[{'OK' if not nan_cols else 'FAIL'}] GFS features complete ({len(gf)} rows)")
        if nan_cols:
            print("      NaN:", nan_cols)
            ok = False

        sanity = {
            "temperature_2m": (-30, 45),
            "relative_humidity_2m": (1, 100),
            "surface_pressure": (850, 1060),
            "precipitation": (0, 150),
            "pwv": (0, 120),
            "cloud_cover": (-1, 101),
        }
        for c, (lo, hi) in sanity.items():
            v = gf[c].to_numpy(float)
            good = (v.min() >= lo) and (v.max() <= hi)
            print(f"      {c:20s} [{v.min():8.2f}, {v.max():8.2f}]  {'OK' if good else 'OUT OF RANGE'}")
            ok = ok and good

    # 4. Validate spatial feature parity if grid CSVs exist
    sp_path = DATA / "features_spatial.csv"
    grid_path = DATA / "grid_5x5.csv"
    if sp_path.exists() and grid_path.exists():
        sp = pd.read_csv(sp_path, parse_dates=["time"]).sort_values("time").reset_index(drop=True)
        grid = pd.read_csv(grid_path, parse_dates=["time"]).sort_values("time").reset_index(drop=True)
        sp_new = F.build_spatial(grid.reset_index(drop=True))
        sp_new.insert(0, "time", grid["time"].to_numpy())
        m = sp.merge(sp_new, on="time", suffixes=("_ref", "_new"))
        sp_bad = []
        for c in F.SPATIAL:
            a = m[f"{c}_ref"].to_numpy(float)
            b = m[f"{c}_new"].to_numpy(float)
            if not np.allclose(a, b, rtol=0, atol=1e-6, equal_nan=True):
                sp_bad.append(c)
        print(f"[{'OK' if not sp_bad else 'FAIL'}] Spatial feature parity ({len(m)} rows)")
        if sp_bad:
            print("      Mismatch:", sp_bad)
            ok = False

    print("\n" + ("ALL CHECKS PASSED" if ok else "CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
