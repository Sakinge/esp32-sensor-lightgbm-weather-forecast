# ESP32 + Sensor & LightGBM Weather Forecast System

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](rain_site/requirements.txt)
[![Hardware: ESP32-S3](https://img.shields.io/badge/Hardware-ESP32--S3%20N16R8-0e7490.svg)](docs/hardware-setup.md)
[![Models: LightGBM](https://img.shields.io/badge/Models-LightGBM%204.x-2563eb.svg)](docs/architecture-and-benchmarks.md)

**RainCast** is an end-to-end IoT and machine learning weather nowcasting & short-term precipitation forecast system combining an **ESP32-S3** hardware sensor node (BME280 + SGP30 + 2.8" ILI9341 TFT), **LightGBM** models trained on Open-Meteo GFS numerical weather prediction fields, **Platt probability calibration**, and a responsive **Flask + ECharts** web dashboard.

The dashboard displays two side-by-side perspectives:
- **Network API Forecast**: Calibrated next-hour and current-hour precipitation probabilities driven solely by Open-Meteo `gfs_seamless` point + 5x5 regional grid features.
- **Local Station Fusion (Experimental)**: Logit-residual LightGBM adjustment incorporating live 1h/3h temperature, humidity, and pressure tendencies measured outdoors by the ESP32-S3 BME280 node, plus wet-bulb precipitation phase estimation (Rain / Sleet / Snow).

---

## Live Dashboard Demo

![RainCast Web Dashboard Demo](docs/assets/demo.gif)

> *Recorded from a live local Flask + ECharts session running the bundled pre-trained LightGBM models (`rain_v1_1h_deploy`, `rain_now_v1_deploy`, and `model_fusion`) against a demo approaching-front dataset with simulated 24-hour ESP32 BME280 telemetry.*

---

## Key Features

- **Calibrated Precipitation Probabilities**: LightGBM classifiers trained on 3-year hourly Open-Meteo GFS series with Platt scaling (`alert = 25%`, `watch = 20%`, selected on a cross-seasonal calibration holdout at <=10% false-alarm rate).
- **Zero-Skew Feature Pipeline**: Single shared feature module ([stage0/features.py](stage0/features.py) == [rain_site/features.py](rain_site/features.py)) enforced by SHA256 verification before packaging releases.
- **25-Point Spatial Nowcasting**: Evaluates surrounding 5x5 GFS grid cells (`+-0.5 deg`, ~25 km resolution) to compute upwind advection, nearest-rain distance, rain fraction, and wind convergence (`div_center`).
- **Real-Time Phase Decomposition**: Estimates `(Rain, Sleet, Snow)` probability breakdown using GFS weather codes and Stull (2011) wet-bulb temperature from live BME280 readings.
- **ESP32-S3 Standalone Terminal**: Polls `/api/forecast` every 5 minutes to render probability gauges, phase, wet-bulb temperature, and local sensor telemetry on an ILI9341 240x320 TFT display while posting BME280 telemetry to `/api/reading`.
- **Resilient Operations**: Decoupled background snapshot generation via `systemd` timers (`refresh.py` -> atomic `latest.json` + SQLite), keeping web serving fast and resilient to upstream API outages.

---

## Model Benchmarks (3-Year Chronological Holdout)

| Task / Model | Input Features | Holdout Total AUC | Onset AUC *(dry -> rain)* | Brier Score |
|---|---|---|---|---|
| Persistence baseline (`precip_sum_3`) | Past 3h rain sum | 0.919 | 0.781 | — |
| **Next-1h Base Model** (`rain_v1_1h_deploy`) | 31 GFS single-point | **0.910** | **0.866** | **0.0797** |
| **Current-Hour Nowcast** (`rain_now_v1_deploy`) | 31 point + 11 spatial (5x5) | **0.935** | — | **0.0702** |
| **Local Residual Fusion** *(Experimental)* | Base logit + 12 station deltas | **0.921** | **0.873** | **0.0759** |

> See [docs/architecture-and-benchmarks.md](docs/architecture-and-benchmarks.md) for ablation experiments, reanalysis-vs-GFS distribution shift analysis, and caveats.

---

## Hardware Architecture

| Module | Interface | ESP32-S3 GPIOs |
|---|---|---|
| 2.8" ILI9341 TFT (240x320) | SPI | `CS=10`, `DC=9`, `RST=8`, `MOSI=11`, `SCK=12`, `BL=13` |
| BME280 (Temp / RH / Pressure) | I2C (`0x76`) | `SDA=4`, `SCL=5`, `3.3V` |
| SGP30 (eCO2 / TVOC) *(optional)* | I2C (`0x58`) | Shared `SDA=4`, `SCL=5`, `3.3V` |

Full wiring tables, Arduino IDE / `arduino-cli` FQBN flags, and bring-up sketches are documented in [docs/hardware-setup.md](docs/hardware-setup.md).

---

## Repository Structure

```text
esp32-sensor-lightgbm-weather-forecast/
├── deploy/                  # systemd service/timer units, Nginx config, env.example
├── docs/                    # Architecture benchmarks & hardware wiring guides
├── firmware/
│   ├── raincast_terminal/   # Main ESP32-S3 telemetry + TFT firmware (secrets.example.h)
│   └── examples/            # Incremental bring-up sketches (serial, I2C, TFT, Wi-Fi, sensors)
├── models/                  # Exported pre-trained LightGBM models (1h base + current nowcast)
├── rain_site/               # Flask web app, inference engine, SQLite store, frontend assets
├── stage0/                  # Data fetchers, feature engineering, CV training, ablation scripts
└── tools/                   # Feature parity verification, release packager, flash script
```

---

## Quick Start

### 1. Run the Dashboard & Forecast Engine Locally

```bash
cd rain_site
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -r requirements.txt

# Configure your target station coordinates (optional defaults shown)
export RAIN_LAT=31.2304
export RAIN_LON=121.4737
export RAIN_PLACE="Demo Station"
export RAIN_TOKEN="your-device-upload-token"

# Generate initial forecast snapshot from Open-Meteo GFS + LightGBM
python refresh.py

# Start web server at http://127.0.0.1:8002
python app.py
```

### 2. Flash the ESP32-S3 Terminal Firmware

```bash
cp firmware/raincast_terminal/secrets.example.h firmware/raincast_terminal/secrets.h
# Edit secrets.h with your 2.4 GHz Wi-Fi credentials, API_BASE URL, and RAIN_TOKEN
```

Flash with Windows PowerShell helper (or Arduino IDE):

```powershell
.\tools\flash.ps1 -Port COM4 -Sketch firmware\raincast_terminal -Monitor
```

### 3. Retrain Models for Your Own Location

All training and evaluation scripts live under [stage0/](stage0/) and accept latitude/longitude CLI arguments or `RAIN_LAT` / `RAIN_LON` environment variables:

```bash
export RAIN_LAT=35.6762
export RAIN_LON=139.6503

python stage0/01_fetch.py 35.6762 139.6503
python stage0/02_features.py
python stage0/06_grid_fetch.py
python stage0/11_gfs_check.py
python stage0/13_train_deploy.py
python stage0/15_train_nowcast.py

# Verify feature parity and build deployment archive dist/rain_site.tar.gz
python tools/check_features_parity.py
python tools/build_rain_site.py
```

### 4. Production Deployment (Linux + systemd + Nginx)

Refer to [rain_site/README.md](rain_site/README.md) and the templates inside [deploy/](deploy/):
- Copy [deploy/env.example](deploy/env.example) to `/etc/raincast/env` and set a strong `RAIN_TOKEN`.
- Install `deploy/rainvision.service`, `deploy/rain-refresh.service`, and `deploy/rain-refresh.timer`.
- Configure TLS and reverse proxy using [deploy/nginx-raincast.conf](deploy/nginx-raincast.conf) + Certbot.

---

## Privacy & Security Design

- Firmware credentials (`WIFI_SSID`, `WIFI_PASS`, `RAIN_TOKEN`, `API_BASE`) are isolated in git-ignored `secrets.h`.
- Backend coordinates and station labels are injected via environment variables (`RAIN_LAT`, `RAIN_LON`, `RAIN_PLACE`).
- Public `/api/forecast` and `/api/reading` payloads expose only the configured display label and sanitized station identifiers without hardware MACs or private location metadata.

---

## License

Released under the [MIT License](LICENSE).
