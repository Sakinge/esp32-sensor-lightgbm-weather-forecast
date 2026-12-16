"""
Local Residual Fusion Model (Experimental)

Trains a shallow GBDT over out-of-fold base LightGBM predictions plus 12 station-vs-GFS
differential features, applying a residual logit offset to the base probability.

Methodological Boundaries
-------------------------
    * Trained on archived surface weather proxies rather than historical ESP32 series.
    * Live inference consumes real-time ESP32 BME280 telemetry (0h, 1h, 3h lags).
    * Adjusts only the next-1h total precipitation probability; does not extrapolate to 24h.
    * Exposed as an experimental side-by-side comparison, not as a replacement for the base model.
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

FEATURES = [
    "temperature", "humidity", "dew_gap", "t_bias", "rh_bias",
    "temp_1h", "temp_3h", "rh_1h", "rh_3h",
    "pressure_1h", "pressure_3h", "trend_bias",
]

RANGES = [(-50, 60), (0, 100), (800, 1100)]


def logit(p: float) -> float:
    p = float(np.clip(p, 1e-4, 1 - 1e-4))
    return float(np.log(p / (1 - p)))


def combine(base: float, delta: float) -> float:
    return float(1.0 / (1.0 + np.exp(-(logit(base) + delta))))


def build_features(x: dict) -> pd.DataFrame:
    t, h, p = float(x["temperature"]), float(x["humidity"]), float(x["pressure"])
    g_t, g_h = float(x["g_temperature"]), float(x["g_humidity"])

    # Dew point via Magnus inversion
    a = np.log(max(h, 1.0) / 100.0) + 17.62 * t / (243.12 + t)
    dew_gap = t - 243.12 * a / (17.62 - a)

    return pd.DataFrame([{
        "temperature": t,
        "humidity": h,
        "dew_gap": dew_gap,
        "t_bias": t - g_t,
        "rh_bias": h - g_h,
        "temp_1h": t - float(x["temperature1"]),
        "temp_3h": t - float(x["temperature3"]),
        "rh_1h": h - float(x["humidity1"]),
        "rh_3h": h - float(x["humidity3"]),
        "pressure_1h": p - float(x["pressure1"]),
        "pressure_3h": p - float(x["pressure3"]),
        "trend_bias": (p - float(x["pressure3"])) - float(x["g_trend"]),
    }], columns=FEATURES)


class FusionModel:
    """Loads residual correction tree; returns (adjusted_probability, raw_logit_delta)."""

    def __init__(self, model_dir: Path):
        model_dir = Path(model_dir)
        self.dir = model_dir
        self.booster = lgb.Booster(model_file=str(model_dir / "correction.txt"))
        if self.booster.feature_name() != FEATURES:
            raise ValueError(f"Fusion model feature mismatch: {self.booster.feature_name()}")
        self.meta = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
        self.version = self.meta.get("trained_at", "unknown")

    def predict(self, x: dict) -> tuple[float, float]:
        for i, key in enumerate(("temperature", "humidity", "pressure")):
            v = float(x[key])
            lo, hi = RANGES[i]
            if not np.isfinite(v) or not (lo <= v <= hi):
                raise ValueError(f"{key} out of physical bounds: {v}")
        frame = build_features(x)
        if frame.isna().any().any():
            raise ValueError("Fusion features contain NaN")
        delta = float(self.booster.predict(frame, raw_score=True)[0])
        return combine(float(x["base"]), delta), delta
