"""
Shared Feature Module -- Single Source of Truth for Training and Live Inference.

Rationale
---------
Feature pipelines split across training notebooks and inference services inevitably
drift (off-by-one shift direction, mismatched unit conversions, reordered columns),
causing silent training-serving skew where models produce wrong predictions without errors.

This module guarantees parity:
    * Training scripts (stage0/13_train_deploy.py, 15_train_nowcast.py) import it
    * Live inference (rain_site/live.py) imports the exact same copy
    * tools/build_rain_site.py enforces a strict SHA256 checksum match before packaging

Conventions
-----------
    * All features use data at time t or strictly earlier (t - k).
    * Future lookup is strictly limited to label `y` via `.shift(-horizon)`.
    * Feature column order in `FEATURES` is fixed; LightGBM relies on column indices.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

RAIN_MM = 0.1          # Meteorological threshold defining a wet hour (mm/h)
HORIZON = 1            # Forecast horizon in hours
LAT = float(os.environ.get("RAIN_LAT", "31.2304"))  # Reference latitude for spatial grid geometry

# Exact model input order matching models/rain_v1_1h_deploy/features.json.
# Do not reorder entries: LightGBM expects identical feature ordering during inference.
FEATURES = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "surface_pressure",
    "pressure_msl",
    "precipitation",
    "cloud_cover",
    "cloud_cover_low",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "shortwave_radiation",
    "td_dep",
    "pres_d3",
    "hour_sin",
    "hour_cos",
    "pwv",
    "pres_d1",
    "pres_d6",
    "temp_d1",
    "temp_d3",
    "rh_d1",
    "precip_sum_3",
    "precip_sum_6",
    "precip_sum_24",
    "rh_mean_3",
    "cloud_mean_3",
    "wind_u",
    "wind_v",
    "doy_sin",
    "doy_cos",
]

# Raw hourly variables requested from Open-Meteo (12 inputs)
RAW_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "surface_pressure",
    "pressure_msl",
    "precipitation",
    "cloud_cover",
    "cloud_cover_low",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "shortwave_radiation",
]

# Spatial features extracted from the 5x5 regional grid (used by nowcast model)
SPATIAL = [
    "up_pcp_near", "up_pcp_far", "up_rh",
    "nb_max_pcp", "rain_frac", "dist_nearest_rain", "dist_upwind_rain",
    "div_center", "pcp_grad_east", "pcp_grad_north", "pres_grad_east",
]


def build_features(df: pd.DataFrame, horizon: int = HORIZON,
                   with_label: bool = True) -> pd.DataFrame:
    """Compute core derived features (dew-point depression, pressure trend, cyclical hour) and optional label.

    Input DataFrame must include all 12 `RAW_VARS` columns and a datetime `time` column.
    """
    missing = [c for c in RAW_VARS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required raw variables: {missing}")

    # 1. Temperature dew-point spread: smaller gap indicates air closer to saturation
    df["td_dep"] = df["temperature_2m"] - df["dew_point_2m"]

    # 2. 3-hour surface pressure tendency: falling pressure signals approaching low/trough
    df["pres_d3"] = df["surface_pressure"].diff(3)

    # 3. Cyclical hour-of-day encoding so 23:00 and 00:00 remain adjacent
    hour = df["time"].dt.hour
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    # 4. Binary target label: the sole place allowed to shift forward
    if with_label:
        df["y"] = (df["precipitation"].shift(-horizon) > RAIN_MM).astype(int)

    return df


def add_provided_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute 17 physical and causal rolling features strictly from t and earlier."""
    t = df["time"]
    p = df["precipitation"]
    pres = df["surface_pressure"]

    # Empirical precipitable water estimate (Reitan 1963 surface dew-point approximation)
    df["pwv"] = np.exp(0.1102 + 0.0614 * df["dew_point_2m"])

    # 1h and 6h pressure tendencies (3h is added in build_features)
    df["pres_d1"] = pres.diff(1)
    df["pres_d6"] = pres.diff(6)

    # Temperature tendencies
    df["temp_d1"] = df["temperature_2m"].diff(1)
    df["temp_d3"] = df["temperature_2m"].diff(3)

    # Relative humidity tendency
    df["rh_d1"] = df["relative_humidity_2m"].diff(1)

    # Causal rolling precipitation sums (right-aligned window ending at t)
    df["precip_sum_3"] = p.rolling(3).sum()
    df["precip_sum_6"] = p.rolling(6).sum()
    df["precip_sum_24"] = p.rolling(24).sum()

    # Causal rolling averages
    df["rh_mean_3"] = df["relative_humidity_2m"].rolling(3).mean()
    df["cloud_mean_3"] = df["cloud_cover"].rolling(3).mean()

    # Decompose circular wind direction into continuous u/v components
    rad = np.deg2rad(df["wind_direction_10m"])
    df["wind_u"] = df["wind_speed_10m"] * np.cos(rad)
    df["wind_v"] = df["wind_speed_10m"] * np.sin(rad)

    # Cyclical seasonality encoding
    doy = t.dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    return df


def prepare(df: pd.DataFrame, horizon: int = HORIZON,
            with_label: bool = True) -> pd.DataFrame:
    """Build all point features (and optional label) on a fresh copy without mutating input."""
    return add_provided_features(build_features(df.copy(), horizon, with_label))


def build_spatial(g: pd.DataFrame, lat: float = LAT) -> pd.DataFrame:
    """Extract 11 spatial features from a 5x5 lat/lon grid centered on index [2][2].

    Grid column naming convention: `{var}_{row_i}_{col_j}` where i,j in 0..4
    (i runs South -> North, j runs West -> East) at 0.25 degree spacing (~25 km).
    """
    n_rows = len(g)
    offsets = np.array([-0.5, -0.25, 0.0, 0.25, 0.5])
    km_per_deg = 111.32
    dlat_km = offsets * km_per_deg
    dlon_km = offsets * km_per_deg * np.cos(np.deg2rad(lat))
    dy_grid, dx_grid = np.meshgrid(dlat_km, dlon_km, indexing="ij")
    dist = np.sqrt(dx_grid ** 2 + dy_grid ** 2)
    bearing = np.degrees(np.arctan2(dx_grid, dy_grid)) % 360

    def cube(var: str) -> np.ndarray:
        cols = [f"{var}_{i}_{j}" for i in range(5) for j in range(5)]
        return g[cols].to_numpy(dtype=float).reshape(n_rows, 5, 5)

    precip = cube("precipitation")
    rh = cube("relative_humidity_2m")
    pres = cube("surface_pressure")
    spd = cube("wind_speed_10m")
    wdir = cube("wind_direction_10m")

    out = pd.DataFrame(index=g.index)

    # 1. Advection-weighted upwind neighborhood features
    phi = np.deg2rad(wdir[:, 2, 2])[:, None, None]
    cos_align = np.cos(np.deg2rad(bearing)[None, :, :] - phi)
    upwind = np.clip(cos_align, 0.0, None) ** 2
    decay = np.exp(-dist[None, :, :] / 40.0)
    weights = upwind * decay

    near = (dist <= 30)[None, :, :]
    far = (dist > 30)[None, :, :]

    def weighted_mean(field: np.ndarray, mask: np.ndarray) -> np.ndarray:
        w = weights * mask
        denom = w.sum(axis=(1, 2))
        num = (w * field).sum(axis=(1, 2))
        return np.where(denom > 1e-9, num / np.maximum(denom, 1e-9), np.nan)

    out["up_pcp_near"] = weighted_mean(precip, near)
    out["up_pcp_far"] = weighted_mean(precip, far)
    out["up_rh"] = weighted_mean(rh, near)

    # 2. Neighborhood rain intensity & proximity metrics
    out["nb_max_pcp"] = precip.max(axis=(1, 2))
    out["rain_frac"] = (precip > RAIN_MM).mean(axis=(1, 2))

    raining = precip > RAIN_MM
    d_broad = np.broadcast_to(dist[None, :, :], precip.shape)
    out["dist_nearest_rain"] = np.where(raining, d_broad, 999.0).min(axis=(1, 2))
    up_mask = cos_align > 0.7
    out["dist_upwind_rain"] = np.where(raining & up_mask, d_broad, 999.0).min(axis=(1, 2))

    # 3. Horizontal wind divergence around the center cell (convection trigger)
    rad = np.deg2rad(wdir)
    u = -spd * np.sin(rad)
    v = -spd * np.cos(rad)
    spacing = 0.25
    dx = 2 * spacing * km_per_deg * np.cos(np.deg2rad(lat))
    dy = 2 * spacing * km_per_deg
    du_dx = (u[:, 2, 3] - u[:, 2, 1]) / dx
    dv_dy = (v[:, 3, 2] - v[:, 1, 2]) / dy
    out["div_center"] = (du_dx + dv_dy) * 100.0

    # 4. Eastward & northward spatial gradients
    dlon_km_step = spacing * km_per_deg * np.cos(np.deg2rad(lat))
    dlat_km_step = spacing * km_per_deg
    out["pcp_grad_east"] = (precip[:, 2, 4] - precip[:, 2, 0]) / (4 * dlon_km_step)
    out["pcp_grad_north"] = (precip[:, 4, 2] - precip[:, 0, 2]) / (4 * dlat_km_step)
    out["pres_grad_east"] = (pres[:, 2, 4] - pres[:, 2, 0]) / (4 * dlon_km_step)

    return out


def check_feature_columns(cols: list[str]) -> None:
    """Validate that feature columns match `FEATURES` exactly in presence and order."""
    if list(cols) != FEATURES:
        missing = [c for c in FEATURES if c not in cols]
        extra = [c for c in cols if c not in FEATURES]
        raise ValueError(
            f"Feature column mismatch: missing={missing}, extra={extra}, "
            f"head={list(cols)[:5]}")
