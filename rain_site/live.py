"""
Live Inference Core -- Fetch GFS Forecasts -> Compute Features -> Run LightGBM -> Emit Snapshot JSON.

Models Supported
----------------
    1. Next-1h Precipitation (`model/`, 31 single-point features)
    2. Current-Hour Nowcast (`model_now/`, 31 point + 11 spatial from 5x5 grid = 42 features)
    3. Experimental Local Station Fusion (`model_fusion/`, 12 ESP32 vs. GFS delta features)

All NWP inputs come from Open-Meteo `forecast-api` (`models=gfs_seamless`), matching training distribution.
Extra non-model variables (`snowfall`, `weather_code`, `freezing_level_height`) drive precipitation phase logic.

Standalone verification:
    python live.py
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests

import features as F
from fusion import FusionModel

TZ_NAME = os.environ.get("RAIN_TZ", "Asia/Shanghai")
TZ = ZoneInfo(TZ_NAME)

LAT = float(os.environ.get("RAIN_LAT", "31.2304"))
LON = float(os.environ.get("RAIN_LON", "121.4737"))
PLACE = os.environ.get("RAIN_PLACE", "Local Monitoring Station").strip() or "Local Monitoring Station"
API = "https://api.open-meteo.com/v1/forecast"
MODEL_NAME = "gfs_seamless"
PAST_DAYS = 2
FORECAST_DAYS = 2
HORIZON_HOURS = 24

# 5x5 spatial grid offsets in degrees (~25 km spacing at 0.25 deg)
GRID_OFFSETS = [-0.5, -0.25, 0.0, 0.25, 0.5]
GRID_VARS = ["precipitation", "relative_humidity_2m", "surface_pressure",
             "wind_speed_10m", "wind_direction_10m"]

# Additional center-point variables for precipitation phase estimation (excluded from GBDT inputs)
EXTRA_CENTER_VARS = ["snowfall", "weather_code", "freezing_level_height"]

# Fallback thresholds; deployed models override from meta.json["operating_point"]
ALERT_P = 0.20
WATCH_P = 0.10

WIND_DIRS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
             "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]

PHASE_LABELS = {"rain": "Rain", "sleet": "Sleet", "snow": "Snow", "none": "Dry"}
SNOW_POTENTIAL_LABELS = {"none": "None", "low": "Low", "mid": "Moderate", "high": "High"}


@dataclass
class Forecast:
    frame: pd.DataFrame
    fetched_at: datetime
    raw: dict[str, Any]


@dataclass
class Grid:
    frame: pd.DataFrame
    fetched_at: datetime
    raw: list


class Model:
    """Loaded once in memory; supports both 31-feature point and 42-feature spatial boosters."""

    def __init__(self, model_dir: Path):
        model_dir = Path(model_dir)
        self.dir = model_dir
        self.booster = lgb.Booster(model_file=str(model_dir / "model.txt"))
        self.features = json.loads((model_dir / "features.json").read_text(encoding="utf-8"))
        self.cal = json.loads((model_dir / "calibrator.json").read_text(encoding="utf-8"))
        self.cal_method = self.cal.get("method", "isotonic")
        if self.cal_method == "platt":
            self.cal_a = float(self.cal["a"])
            self.cal_b = float(self.cal["b"])
        else:
            self.cal_x = np.asarray(self.cal["x"], dtype=float)
            self.cal_y = np.asarray(self.cal["y"], dtype=float)
        self.meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
        self.version = self.meta.get("version", "unknown")
        op = self.meta.get("operating_point") or {}
        self.alert_p = float(op.get("alert_p", ALERT_P))
        self.watch_p = float(op.get("watch_p", WATCH_P))

    def calibrate(self, raw: np.ndarray) -> np.ndarray:
        if self.cal_method == "platt":
            clipped = np.clip(raw, 1e-6, 1 - 1e-6)
            z = np.log(clipped / (1 - clipped))
            return 1.0 / (1.0 + np.exp(-(self.cal_a * z + self.cal_b)))
        return np.interp(raw, self.cal_x, self.cal_y)

    def predict(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        missing = [c for c in self.features if c not in frame.columns]
        if missing:
            raise ValueError(f"Model {self.version} missing features: {missing[:8]}")
        raw = self.booster.predict(frame[self.features])
        return raw, self.calibrate(raw)


def _get_json(params: dict[str, Any], tries: int = 3) -> Any:
    last_err: Exception | None = None
    for attempt in range(1, tries + 1):
        try:
            r = requests.get(API, params=params, timeout=40)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429:
                wait = 20 * attempt
                time.sleep(wait)
                last_err = RuntimeError(f"HTTP 429 rate limited, waited {wait}s")
                continue
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
        except Exception as exc:
            last_err = exc
            if attempt < tries:
                time.sleep(5 * attempt)
    raise RuntimeError(f"Open-Meteo request failed: {last_err}")


def fetch_forecast(lat: float = LAT, lon: float = LON,
                   past_days: int = PAST_DAYS, forecast_days: int = FORECAST_DAYS) -> Forecast:
    body = _get_json({
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(F.RAW_VARS + EXTRA_CENTER_VARS),
        "models": MODEL_NAME,
        "timezone": TZ_NAME,
        "past_days": past_days,
        "forecast_days": forecast_days,
    })
    if "hourly" not in body:
        raise ValueError(f"Response missing hourly payload: {str(body)[:200]}")

    h = body["hourly"]
    frame = pd.DataFrame({"time": pd.to_datetime(h["time"])})
    for var in F.RAW_VARS + EXTRA_CENTER_VARS:
        frame[var] = pd.to_numeric(pd.Series(h[var]), errors="coerce")
    frame = frame.sort_values("time").reset_index(drop=True)

    if frame[F.RAW_VARS].isna().any().any():
        bad = frame[F.RAW_VARS].isna().sum()
        raise ValueError(f"Forecast contains missing values: {bad[bad > 0].to_dict()}")
    return Forecast(frame=frame, fetched_at=datetime.now(TZ), raw=body)


def fetch_grid(lat: float = LAT, lon: float = LON,
               past_days: int = PAST_DAYS, forecast_days: int = FORECAST_DAYS) -> Grid:
    """Fetch all 25 spatial grid points in one comma-separated Open-Meteo API request."""
    lats = ",".join(f"{lat + o:.4f}" for o in GRID_OFFSETS for _ in GRID_OFFSETS)
    lons = ",".join(f"{lon + o:.4f}" for _ in GRID_OFFSETS for o in GRID_OFFSETS)
    # Row-major order: latitude stays constant across each 5-point longitude row
    body = _get_json({
        "latitude": lats,
        "longitude": lons,
        "hourly": ",".join(GRID_VARS),
        "models": MODEL_NAME,
        "timezone": TZ_NAME,
        "past_days": past_days,
        "forecast_days": forecast_days,
    })
    if not isinstance(body, list) or len(body) != 25:
        raise ValueError(
            f"Expected 25 grid responses, received {type(body)} / {len(body) if isinstance(body, list) else '?'}")

    times = pd.to_datetime(body[0]["hourly"]["time"])
    cols: dict[str, Any] = {"time": times}
    for i in range(5):
        for j in range(5):
            item = body[i * 5 + j]["hourly"]
            for var in GRID_VARS:
                cols[f"{var}_{i}_{j}"] = pd.to_numeric(pd.Series(item[var]), errors="coerce")
    frame = pd.DataFrame(cols).sort_values("time").reset_index(drop=True)
    if frame.drop(columns=["time"]).isna().any().any():
        raise ValueError("Grid forecast contains missing values")
    return Grid(frame=frame, fetched_at=datetime.now(TZ), raw=body)


def _wind_text(deg: float) -> str:
    if deg is None or (isinstance(deg, float) and np.isnan(deg)):
        return "--"
    idx = int((deg % 360) / 22.5 + 0.5) % 16
    return WIND_DIRS[idx]


def _prob(p: float) -> float:
    """Cap public probabilities at 99% to avoid expressing 100% certainty."""
    return round(min(max(float(p), 0.0), 0.99), 4)


def _sensor_t_rh(sensor: dict | None, now_local: datetime,
                 max_age_min: int = 45) -> tuple[float, float] | None:
    """Extract fresh ESP32 temperature & humidity for local wet-bulb phase estimation."""
    if not sensor:
        return None
    ts = sensor.get("ts") or sensor.get("received_at")
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(str(ts))
    except ValueError:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(TZ).replace(tzinfo=None)
    age_min = (now_local - dt).total_seconds() / 60.0
    if age_min < 0 or age_min > max_age_min:
        return None
    try:
        t = float(sensor.get("temperature"))
        rh = float(sensor.get("humidity"))
    except (TypeError, ValueError):
        return None
    if not (-50 <= t <= 60 and 0 <= rh <= 100):
        return None
    return t, rh


def _parse_local_ts(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(TZ).replace(tzinfo=None)
    return dt


def _pick_sample(samples: list[tuple[datetime, dict]], target: datetime,
                 max_gap_min: int = 15) -> tuple[datetime, dict] | None:
    """Pick closest reading at or before target hour; reject if older than max_gap_min."""
    for ts, row in reversed(samples):
        if ts <= target:
            if (target - ts).total_seconds() / 60.0 > max_gap_min:
                return None
            return ts, row
    return None


def _build_fusion(readings: list[dict] | None, now_local: datetime, now_hour: datetime,
                  current_row: pd.Series, target_row: pd.Series, base_p: float,
                  qpf: float, g_trend: float, sensor_t_rh: tuple[float, float] | None,
                  model: "Model", fusion_model: FusionModel | None) -> dict[str, Any]:
    """Local residual fusion: base probability + ESP32 0h/1h/3h observations."""
    if fusion_model is None:
        return {"available": False, "reason": "Local fusion model not loaded"}
    meta = fusion_model.meta
    fallback_metrics = meta.get("metrics", {})
    if not readings:
        return {"available": False, "reason": "No station sensor history available", "metrics": fallback_metrics}
    if (meta.get("sha") != model.meta.get("features_sha256")
            or meta.get("trained_at") != model.meta.get("trained_at")):
        return {"available": False, "reason": "Base model version changed; fusion paused", "metrics": fallback_metrics}

    samples = []
    for item in readings:
        ts = _parse_local_ts(item.get("ts"))
        if ts is not None:
            samples.append((ts, item))
    samples.sort(key=lambda x: x[0])
    if not samples:
        return {"available": False, "reason": "Invalid device reading timestamps", "metrics": fallback_metrics}
    latest_ts = samples[-1][0]
    if (now_local - latest_ts).total_seconds() > 20 * 60:
        return {"available": False, "reason": "Device offline for more than 20 minutes", "metrics": fallback_metrics}

    picked = {}
    for lag in (0, 1, 3):
        s = _pick_sample(samples, now_hour - timedelta(hours=lag))
        if s is None:
            return {"available": False, "reason": f"Missing hourly reading from {lag}h ago", "metrics": fallback_metrics}
        picked[lag] = s

    s0, r0 = picked[0]
    _, r1 = picked[1]
    _, r3 = picked[3]
    try:
        x = {
            "temperature": float(r0["temperature"]),
            "humidity": float(r0["humidity"]),
            "pressure": float(r0["pressure"]),
            "temperature1": float(r1["temperature"]),
            "temperature3": float(r3["temperature"]),
            "humidity1": float(r1["humidity"]),
            "humidity3": float(r3["humidity"]),
            "pressure1": float(r1["pressure"]),
            "pressure3": float(r3["pressure"]),
            "g_temperature": float(current_row["temperature_2m"]),
            "g_humidity": float(current_row["relative_humidity_2m"]),
            "g_trend": float(g_trend),
            "base": float(base_p),
        }
        local, raw_delta = fusion_model.predict(x)
    except (TypeError, ValueError, KeyError) as exc:
        return {"available": False, "reason": f"Fusion input error: {type(exc).__name__}"}

    local = _prob(local)
    ph = estimate_phase(target_row, local, qpf, t_rh=sensor_t_rh)
    return {
        "available": True,
        "base": round(_prob(base_p), 4),
        "local": local,
        "delta": round(local - _prob(base_p), 4),
        "raw_delta": round(raw_delta, 4),
        "sample_time": s0.isoformat(timespec="minutes"),
        "latest_reading": latest_ts.isoformat(timespec="minutes"),
        "phases": ph["phases"],
        "phase_label": ph["label"],
        "snow_potential": ph["snow_potential"],
        "metrics": meta.get("metrics", {}),
        "model_trained_at": meta.get("trained_at"),
        "note": "Experimental: trained on archived surface proxies; not independently verified with a rain gauge",
    }


def _level(p: float, alert_p: float, watch_p: float) -> dict[str, str]:
    if p >= alert_p:
        return {"key": "high", "label": "Likely", "advice": "Carry an umbrella and watch for short-term rain"}
    if p >= watch_p:
        return {"key": "mid", "label": "Possible", "advice": "Consider carrying an umbrella as a precaution"}
    return {"key": "low", "label": "Low", "advice": "No rain gear needed right now"}


def _wet_bulb(t: float, rh: float) -> float:
    """Stull (2011) wet-bulb temperature approximation; t in degC, rh in %."""
    t = float(t)
    rh = float(np.clip(rh, 1, 100))
    return (t * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
            + np.arctan(t + rh) - np.arctan(rh - 1.676331)
            + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh)
            - 4.686035)


def _phase_weights(row: pd.Series, t_rh: tuple[float, float] | None = None) -> tuple[dict[str, float], str]:
    """Compute conditional phase weights (sum = 1) and human-readable attribution.

    Uses live BME280 t_rh for wet-bulb calculation when available; GFS weather codes take precedence.
    """
    t = float(row.get("temperature_2m", np.nan))
    rh = float(row.get("relative_humidity_2m", np.nan))
    if t_rh is not None:
        t, rh = float(t_rh[0]), float(t_rh[1])
    code_raw = row.get("weather_code", np.nan)
    snow_cm_raw = row.get("snowfall", 0.0)
    try:
        snow_cm = 0.0 if (snow_cm_raw is None or math.isnan(float(snow_cm_raw))) else float(snow_cm_raw)
    except (TypeError, ValueError):
        snow_cm = 0.0
    try:
        code = None if (code_raw is None or math.isnan(float(code_raw))) else int(code_raw)
    except (TypeError, ValueError):
        code = None

    if math.isnan(t) or math.isnan(rh):
        weights = {"rain": 0.70, "sleet": 0.15, "snow": 0.15}
        reason = "Missing T/RH; falling back to climatological weights"
    else:
        tw = float(_wet_bulb(t, rh))
        if tw <= 0.5:
            weights, reason = {"rain": 0.03, "sleet": 0.12, "snow": 0.85}, f"Wet-bulb {tw:.1f} C"
        elif tw <= 1.5:
            weights, reason = {"rain": 0.15, "sleet": 0.30, "snow": 0.55}, f"Wet-bulb {tw:.1f} C"
        elif tw <= 2.5:
            weights, reason = {"rain": 0.40, "sleet": 0.40, "snow": 0.20}, f"Wet-bulb {tw:.1f} C"
        elif tw <= 3.5:
            weights, reason = {"rain": 0.80, "sleet": 0.17, "snow": 0.03}, f"Wet-bulb {tw:.1f} C"
        else:
            weights, reason = {"rain": 0.97, "sleet": 0.03, "snow": 0.00}, f"Wet-bulb {tw:.1f} C"

    if code in (71, 73, 75, 77):
        weights, reason = {"rain": 0.05, "sleet": 0.10, "snow": 0.85}, f"GFS WMO code {code} (snow)"
    elif code in (66, 67):
        weights, reason = {"rain": 0.10, "sleet": 0.80, "snow": 0.10}, f"GFS WMO code {code} (freezing rain)"
    elif code in (51, 53, 55, 61, 63, 65, 80, 81, 82):
        weights, reason = {"rain": 0.92, "sleet": 0.06, "snow": 0.02}, f"GFS WMO code {code} (rain)"
    elif code in (95, 96, 99):
        weights, reason = {"rain": 0.95, "sleet": 0.05, "snow": 0.00}, f"GFS WMO code {code} (thunderstorm)"
    elif snow_cm > 0.01:
        weights, reason = {"rain": 0.10, "sleet": 0.15, "snow": 0.75}, f"GFS snowfall {snow_cm:.1f} cm"

    total = sum(weights.values())
    weights = {k: v / total for k, v in weights.items()}
    return weights, reason


def estimate_phase(row: pd.Series, precip_p: float, qpf: float | None = None,
                   t_rh: tuple[float, float] | None = None) -> dict[str, Any]:
    """Decompose total precipitation probability into additive rain/sleet/snow shares."""
    t = float(row.get("temperature_2m", np.nan))
    rh = float(row.get("relative_humidity_2m", np.nan))
    if t_rh is not None:
        t, rh = float(t_rh[0]), float(t_rh[1])
    code_raw = row.get("weather_code", np.nan)
    snow_cm_raw = row.get("snowfall", 0.0)
    if qpf is None:
        try:
            qpf = float(row.get("precipitation", 0.0))
        except (TypeError, ValueError):
            qpf = 0.0
    try:
        snow_cm = 0.0 if (snow_cm_raw is None or math.isnan(float(snow_cm_raw))) else float(snow_cm_raw)
    except (TypeError, ValueError):
        snow_cm = 0.0
    try:
        code = None if (code_raw is None or math.isnan(float(code_raw))) else int(code_raw)
    except (TypeError, ValueError):
        code = None
    wet_bulb = None if (math.isnan(t) or math.isnan(rh)) else round(float(_wet_bulb(t, rh)), 1)
    source = "sensor" if t_rh is not None else "gfs"

    if precip_p < 0.05 or (float(qpf) <= 0.05 and precip_p < 0.10):
        phases = {"rain": 0.0, "sleet": 0.0, "snow": 0.0}
        return {
            "type": "none",
            "label": PHASE_LABELS["none"],
            "wet_bulb": wet_bulb,
            "snowfall_cm": round(snow_cm, 2),
            "weather_code": code,
            "reason": "No significant precipitation expected this hour",
            "snow_potential": "none",
            "snow_potential_label": SNOW_POTENTIAL_LABELS["none"],
            "phases": phases,
            "weights": {"rain": 0.0, "sleet": 0.0, "snow": 0.0},
            "source": source,
        }

    weights, reason = _phase_weights(row, t_rh)
    if t_rh is not None and reason.startswith("Wet-bulb"):
        reason = "Local " + reason.lower()
    phases = {k: round(float(precip_p) * w, 4) for k, w in weights.items()}
    phase = max(weights, key=weights.get)

    snow_p = phases["snow"]
    if snow_p >= 0.40:
        potential = "high"
    elif snow_p >= 0.20:
        potential = "mid"
    elif snow_p >= 0.10:
        potential = "low"
    else:
        potential = "none"

    return {
        "type": phase,
        "label": PHASE_LABELS[phase],
        "wet_bulb": wet_bulb,
        "snowfall_cm": round(snow_cm, 2),
        "weather_code": code,
        "reason": reason,
        "snow_potential": potential,
        "snow_potential_label": SNOW_POTENTIAL_LABELS[potential],
        "phases": phases,
        "weights": {k: round(v, 4) for k, v in weights.items()},
        "source": source,
    }


def build_snapshot(fc: Forecast, model: Model, now: datetime | None = None,
                   sensor: dict | None = None, grid: Grid | None = None,
                   now_model: Model | None = None,
                   readings: list[dict] | None = None,
                   fusion_model: FusionModel | None = None,
                   lat: float = LAT) -> dict[str, Any]:
    """Assemble web & ESP32 JSON forecast snapshot from GFS data, LightGBM models, and ESP32 state."""
    now = now or datetime.now(TZ)
    now_local = now.astimezone(TZ).replace(tzinfo=None)
    now_hour = now_local.replace(minute=0, second=0, microsecond=0)
    sensor_t_rh = _sensor_t_rh(sensor, now_local)
    alert_p = getattr(model, "alert_p", ALERT_P)
    watch_p = getattr(model, "watch_p", WATCH_P)

    feat = F.prepare(fc.frame, with_label=False)
    times = pd.to_datetime(feat["time"])
    idx = int((times <= now_hour).sum()) - 1
    if idx < 24:
        raise ValueError(f"Insufficient history window: index {idx}, need >= 24 hours")
    if idx + HORIZON_HOURS >= len(feat):
        raise ValueError(f"Insufficient forecast window: index {idx}/{len(feat)}")

    # ---------- Next-1h Base Model ----------
    rows = feat.iloc[idx:idx + HORIZON_HOURS]
    raw, prob = model.predict(rows)

    current_row = feat.iloc[idx]
    target_row = feat.iloc[idx + 1]
    target_time = pd.Timestamp(target_row["time"])

    series = []
    for k in range(HORIZON_HOURS):
        target = feat.iloc[idx + k + 1]
        t = pd.Timestamp(target["time"])
        p = _prob(prob[k])
        qpf = round(float(target["precipitation"]), 2)
        ph = estimate_phase(target, p, qpf)
        series.append({
            "time": t.isoformat(timespec="minutes"),
            "hour": int(t.hour),
            "label": f"{t.hour:02d}:00",
            "probability": p,
            "qpf": qpf,
            "level": _level(p, alert_p, watch_p)["key"],
            "phase": ph["type"],
            "phase_label": ph["label"],
            "phases": ph["phases"],
            "snow_potential": ph["snow_potential"],
        })

    current_p = _prob(prob[0])
    phase_next = estimate_phase(target_row, current_p, round(float(target_row["precipitation"]), 2))

    core = [{"hours": k + 1, "probability": _prob(prob[k]),
             "time": series[k]["time"], "phase": series[k]["phase"],
             "phase_label": series[k]["phase_label"]}
            for k in range(min(3, len(prob)))]

    next_alert = None
    for item in series[:12]:
        if item["probability"] >= alert_p:
            next_alert = {"time": item["time"], "probability": item["probability"]}
            break

    pressure_3h = None
    if idx >= 3:
        pressure_3h = round(float(current_row["surface_pressure"] - feat["surface_pressure"].iloc[idx - 3]), 2)

    now_block = {
        "time": pd.Timestamp(current_row["time"]).isoformat(timespec="minutes"),
        "temperature": round(float(current_row["temperature_2m"]), 1),
        "humidity": round(float(current_row["relative_humidity_2m"]), 0),
        "dew_point": round(float(current_row["dew_point_2m"]), 1),
        "pressure": round(float(current_row["surface_pressure"]), 1),
        "pressure_trend_3h": pressure_3h,
        "wind_speed": round(float(current_row["wind_speed_10m"]), 1),
        "wind_gust": round(float(current_row["wind_gusts_10m"]), 1),
        "wind_dir": _wind_text(float(current_row["wind_direction_10m"])),
        "cloud": round(float(current_row["cloud_cover"]), 0),
        "precip_now": round(float(current_row["precipitation"]), 2),
        "is_raining": bool(float(current_row["precipitation"]) > F.RAIN_MM),
    }

    # ---------- Current-Hour Nowcast (GFS center + 5x5 grid) ----------
    nowcast = None
    if grid is not None and now_model is not None:
        spatial = F.build_spatial(grid.frame, lat=lat)
        spatial.insert(0, "time", grid.frame["time"].to_numpy())
        merged = feat.merge(spatial, on="time", how="inner")
        if len(merged) > 0:
            m_idx = int((pd.to_datetime(merged["time"]) <= now_hour).sum()) - 1
            if m_idx >= 0:
                raw_now, p_now = now_model.predict(merged.iloc[[m_idx]])
                p_now = _prob(p_now[0])
                row_now = merged.iloc[m_idx]
                g_idx = int((pd.to_datetime(grid.frame["time"]) <= current_row["time"]).sum()) - 1
                g_row = grid.frame.iloc[g_idx]
                cells = [[round(float(g_row[f"precipitation_{i}_{j}"]), 2) for j in range(5)]
                         for i in range(5)]
                nowcast = {
                    "probability": p_now,
                    "raw_probability": round(float(raw_now[0]), 4),
                    "time": pd.Timestamp(current_row["time"]).isoformat(timespec="minutes"),
                    "level": _level(p_now, now_model.alert_p, now_model.watch_p),
                    "alert_threshold": now_model.alert_p,
                    "watch_threshold": now_model.watch_p,
                    "rain_fraction": round(float(row_now["rain_frac"]), 2),
                    "nearest_rain_km": (None if float(row_now["dist_nearest_rain"]) >= 999
                                        else round(float(row_now["dist_nearest_rain"]), 1)),
                    "nb_max_mm": round(float(row_now["nb_max_pcp"]), 2),
                    "grid_mm": cells,
                    "model_version": now_model.version,
                    "note": "Model estimate from current GFS field + 5x5 grid, not direct measurement",
                }

    # ---------- Current-Hour Phase Estimation ----------
    phase = estimate_phase(
        current_row,
        nowcast["probability"] if nowcast else current_p,
        float(current_row["precipitation"]),
        t_rh=sensor_t_rh,
    )
    phase["uses_nowcast"] = nowcast is not None
    if nowcast:
        nowcast["phases"] = phase["phases"]
        nowcast["phase"] = phase["type"]
        nowcast["phase_label"] = phase["label"]

    # ---------- Local Residual Fusion (Experimental, +1h only) ----------
    fusion = _build_fusion(
        readings, now_local, now_hour, current_row, target_row,
        current_p, round(float(target_row["precipitation"]), 2),
        float(now_block.get("pressure_trend_3h") or 0.0),
        sensor_t_rh, model, fusion_model,
    )

    max12 = max((s["probability"] for s in series[:12]), default=0.0)
    snapshot = {
        "generated_at": now_local.isoformat(timespec="seconds"),
        "source": {
            "name": "Open-Meteo",
            "model": MODEL_NAME,
            "api": API,
            "fetched_at": fc.fetched_at.replace(tzinfo=None).isoformat(timespec="seconds"),
            "grid_fetched_at": (grid.fetched_at.replace(tzinfo=None).isoformat(timespec="seconds")
                                if grid else None),
        },
        "location": {"name": PLACE},
        "model": {
            "version": model.version,
            "n_trees": model.meta.get("n_trees"),
            "n_features": model.meta.get("n_features"),
            "trained_at": model.meta.get("trained_at"),
            "metrics": model.meta.get("metrics_holdout", {}),
            "features_sha256": model.meta.get("features_sha256"),
        },
        "model_now": ({
            "version": now_model.version,
            "n_trees": now_model.meta.get("n_trees"),
            "n_features": now_model.meta.get("n_features"),
            "metrics": now_model.meta.get("metrics_holdout", {}),
        } if now_model else None),
        "now": now_block,
        "current": {
            "probability": round(current_p, 4),
            "target_time": target_time.isoformat(timespec="minutes"),
            "level": _level(current_p, alert_p, watch_p),
            "alert_threshold": alert_p,
            "watch_threshold": watch_p,
            "phase": phase_next["type"],
            "phase_label": phase_next["label"],
            "phases": phase_next["phases"],
        },
        "nowcast": nowcast,
        "fusion": fusion,
        "phase": phase,
        "core": core,
        "series": series,
        "summary": {
            "max_12h": round(float(max12), 4),
            "next_alert": next_alert,
        },
        "sensor": sensor,
    }
    return snapshot


def main() -> None:
    """CLI self-check: print live forecast inference without writing state."""
    here = Path(__file__).resolve().parent
    model = Model(here / "model")
    now_model = Model(here / "model_now")
    fc = fetch_forecast()
    grid = fetch_grid()
    snap = build_snapshot(fc, model, grid=grid, now_model=now_model)
    cur = snap["current"]
    now = snap["now"]
    print(f"Station   : {snap['location']['name']}")
    print(f"Generated : {snap['generated_at']}   Source: {snap['source']['model']}")
    print(f"GFS Field : {now['temperature']} C  {now['humidity']:.0f}%  "
          f"{now['pressure']} hPa  {now['wind_dir']} {now['wind_speed']} m/s  Cloud {now['cloud']:.0f}%")
    if snap["nowcast"]:
        nc = snap["nowcast"]
        print(f"Nowcast   : {nc['probability']:.1%} (model estimate)  "
              f"Grid rain={nc['rain_fraction']:.0%}  Nearest={nc['nearest_rain_km']} km")
    print(f"Phase     : {snap['phase']['label']} (wet-bulb {snap['phase']['wet_bulb']} C, "
          f"{snap['phase']['reason']}; snow potential={snap['phase']['snow_potential_label']})")
    print(f"Next 1h   : {cur['probability']:.1%}  {cur['level']['label']} ({cur['level']['advice']})")
    print("\nNext 24 Hours:")
    for s in snap["series"]:
        bar = "#" * int(round(s["probability"] * 30))
        print(f"  {s['label']}  {s['probability']:6.1%}  {bar:<30s}  {s['qpf']:.1f}mm  {s['phase_label']}")
    print(f"\nMax Next 12h: {snap['summary']['max_12h']:.1%}")


if __name__ == "__main__":
    main()
