# RainCast Web Service & Inference API

Flask dashboard and LightGBM inference service combining Open-Meteo `gfs_seamless`
forecasts with live ESP32-S3 + BME280 telemetry.

---

## Directory Layout

```text
rain_site/
├── app.py            Flask web server (read-only snapshots + telemetry ingest)
├── live.py           GFS fetcher -> feature engineering -> LightGBM inference -> snapshot JSON
├── refresh.py        Timer job writing latest.json / rain.db / status.json atomically
├── store.py          SQLite persistence helper (WAL mode)
├── features.py       Shared feature pipeline (must match stage0/features.py SHA256)
├── fusion.py         Experimental local residual correction tree
├── model/            rain_v1_1h_deploy (next-1h point forecast, 31 features)
├── model_now/        rain_now_v1_deploy (current-hour spatial nowcast, 42 features)
├── model_fusion/     Residual correction tree + evaluation metrics JSON
├── templates/        index.html
├── static/           style.css, app.js, vendor/echarts.min.js
└── data/             Runtime state: latest.json, rain.db, status.json (gitignored)
```

---

## HTTP API Reference

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Interactive dual-panel dashboard |
| `GET` | `/api/forecast` | Latest JSON forecast snapshot |
| `GET` | `/api/health` | Service health check (returns HTTP 503 if stale >30m) |
| `GET` | `/api/reading` | Latest sensor telemetry reading |
| `POST` | `/api/reading` | Upload BME280 telemetry (`X-Rain-Token` required when `RAIN_TOKEN` is set) |
| `GET` | `/api/readings?hours=24` | Recent temperature/humidity/pressure history |

### Example Sensor Upload (`POST /api/reading`)

```json
POST /api/reading
X-Rain-Token: <token>
Content-Type: application/json

{
  "temperature": 18.4,
  "humidity": 72.5,
  "pressure": 1012.3,
  "rain": false,
  "source": "esp32-station"
}
```

Accepted bounds: `-50 <= temperature <= 60` C, `0 <= humidity <= 100` %, `800 <= pressure <= 1100` hPa.

---

## Environment Configuration

See [../deploy/env.example](../deploy/env.example):

```env
RAIN_HOME=/var/www/rain
RAIN_TOKEN=change-me
RAIN_LAT=31.2304
RAIN_LON=121.4737
RAIN_PLACE=Local Monitoring Station
RAIN_TZ=Asia/Shanghai
```

---

## Operations

```bash
# Service status & timer schedule
systemctl status rainvision --no-pager
systemctl list-timers rain-refresh.timer

# Manual forecast refresh
sudo systemctl start rain-refresh.service
sudo journalctl -u rain-refresh -n 30 --no-pager

# Health check
curl -s http://127.0.0.1:8002/api/health
```
