# Architecture, Model Validation & Known Boundaries

RainCast intentionally separates offline model validation from real-time deployment constraints so reported metrics reflect realistic operational performance rather than idealized reanalysis accuracy.

---

## 1. System Pipeline

```text
+-----------------------+        Open-Meteo API        +------------------------+
| Open-Meteo GFS        | ---------------------------> | refresh.py (10m timer) |
| - 12 center variables |                              |  - features.py (31+11) |
| - 5x5 regional grid   |                              |  - LightGBM + Platt    |
+-----------------------+                              |  - atomic snapshot JSON|
                                                       +-----------+------------+
                                                                   |
                                                             SQLite + latest.json
                                                                   |
+-----------------------+   POST /api/reading (5m)     +-----------v------------+
| ESP32-S3 Sensor Node  | ---------------------------> | Flask API + Web UI     |
| - BME280 (T, RH, P)   |                              |  - Side-by-side cards  |
| - SGP30 (eCO2, TVOC)  | <--- GET /api/forecast ----- |  - ECharts 24h views   |
| - 2.8" ILI9341 TFT    |         (5m polling)         |  - Wet-bulb phase logic|
+-----------------------+                              +------------------------+
```

- **Snapshot Decoupling**: `app.py` never calls external weather APIs during HTTP requests; `refresh.py` updates `data/latest.json` atomically so requests respond immediately even if upstream APIs experience downtime or rate limits.
- **Training-Serving Parity**: `stage0/features.py` is identical to `rain_site/features.py`, verified by SHA256 fingerprint in `tools/build_rain_site.py`.

---

## 2. Empirical Model Evaluation (3-Year Hourly Series)

Evaluated chronologically using a strict 70% train / 30% holdout split (`26,304` hourly records over 3 full years so the test window covers all four seasons).

Because persistence ("if raining now, raining in 1 hour") already scores high overall AUC (`~0.919`), **rain-onset AUC** (evaluated strictly on hours where it is *not* currently raining) is used as the primary early-warning metric:

| Model Variant | Features | Total ROC-AUC | **Onset ROC-AUC** | Operational Status |
|---|---|---|---|---|
| Persistence baseline (`precip_sum_3`) | — | 0.919 | 0.781 | Baseline |
| Logistic Regression (`ERA5`/`archive`) | 31 point | 0.943 | 0.857 | Offline reference |
| LightGBM (`archive` input, `rain_v1_1h`) | 31 point | 0.956 | 0.888 | Cannot deploy (reanalysis has 5-day lag) |
| LightGBM (reanalysis point + 5x5 grid) | 42 point+spatial | 0.971 | 0.944 | Unrealistic upper bound |
| **`rain_v1_1h_deploy` (GFS forecast input)** | **31 point** | **0.910** | **0.866** | **Deployed: Next-1h Forecast** |
| **`rain_now_v1_deploy` (GFS + 5x5 grid)** | **42 point+spatial** | **0.935** | — | **Deployed: Current-Hour Nowcast** |
| `model_fusion` (Residual Logit Tree) | Base + 12 diffs | 0.921 | 0.873 | Deployed: Experimental Local Adjustment |

### Key Methodological Findings

1. **Reanalysis vs. Live Forecast Distribution Shift**: Training on `archive-api` reanalysis variables achieves `0.944` onset AUC, but ERA5 is delayed by 5 days and cannot be queried live. Deploying on `gfs_seamless` drops onset AUC to the honest operational regime (~`0.866–0.879`).
2. **Causal Block-Smoothing Audit**: Some upstream NWP archives average 6-hour accumulated precipitation evenly across hourly timestamps, creating future leakage in offline backtests. Switching training features to hourly GFS (`gfs_seamless`) removes this bias.
3. **Platt Scaling Calibration**: `scale_pos_weight` stretches raw GBDT probabilities toward extremes, and small isotonic calibrators produce sharp step discontinuities near high probabilities. Fitting 2-parameter Platt sigmoid calibration on a cross-seasonal 15% stratified day sample yields smooth probability calibration (`Brier = 0.0797` for 1h, `0.0702` for nowcast).
4. **Precipitation Phase Decomposition**: Over 3 years, only ~54 hours experienced snowfall—far too sparse for supervised ML classification. RainCast computes conditional phase weights `(rain, sleet, snow)` using GFS `weather_code` / `snowfall` overrides and Stull (2011) wet-bulb temperature computed from live ESP32 BME280 measurements when fresh (`< 45` min).

---

## 3. Experimental Boundaries

- **24-Hour Outlook**: The deployed 1-hour model steps iteratively across future hourly GFS fields; values beyond `+3h` should be interpreted as extrapolated guidance.
- **Residual Fusion Model**: Trained against out-of-fold base predictions plus 12 surface-vs-GFS delta features (`temperature`, `humidity`, 1h/3h tendencies, pressure trend difference) using archived surface proxy measurements prior to sustained rain-gauge instrumentation. Displayed as an experimental side-by-side comparison and automatically paused if ESP32 telemetry drops for > 20 minutes.
