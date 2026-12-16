"""
RainCast Web Dashboard & Device Telemetry API (Flask)

Narrow responsibility: serve pre-computed forecast snapshots to web browsers and
ESP32 terminals, and ingest environmental sensor telemetry into SQLite.
No live weather API calls or LightGBM inference execute on the web request path.

Endpoints
---------
    GET  /                       Web dashboard
    GET  /api/forecast           Latest JSON forecast snapshot
    GET  /api/health             Service health check (503 when stale/uninitialized)
    GET  /api/reading            Latest ESP32 sensor reading
    POST /api/reading            Ingest temperature/humidity/pressure telemetry
    GET  /api/readings?hours=24  Historical sensor readings

Environment Variables
---------------------
    RAIN_HOME   Root directory containing data/ and models/ (default: script parent)
    RAIN_TOKEN  Shared secret checked against X-Rain-Token header on POST /api/reading
    RAIN_PLACE  Public station label rendered in API payloads and page header
    RAIN_TZ     IANA timezone identifier (default: Asia/Shanghai)
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from flask import Flask, jsonify, render_template, request

import store

TZ_NAME = os.environ.get("RAIN_TZ", "Asia/Shanghai")
TZ = ZoneInfo(TZ_NAME)
HOME = Path(os.environ.get("RAIN_HOME", Path(__file__).resolve().parent))
DATA = HOME / "data"
DB = DATA / "rain.db"
LATEST = DATA / "latest.json"
STATUS = DATA / "status.json"
TOKEN = os.environ.get("RAIN_TOKEN", "").strip()
PUBLIC_LOCATION_NAME = os.environ.get("RAIN_PLACE", "Local Monitoring Station").strip() or "Local Monitoring Station"
STALE_MINUTES = 30

app = Flask(__name__)
app.json.ensure_ascii = False


@app.after_request
def _no_cache_html(resp):
    """Prevent stale HTML caching after template or UI updates."""
    if resp.mimetype == "text/html":
        resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        resp.headers["Pragma"] = "no-cache"
    return resp


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _sanitize_sensor(sensor: dict | None) -> dict | None:
    if not isinstance(sensor, dict):
        return sensor
    out = dict(sensor)
    if not str(out.get("source") or "").strip():
        out["source"] = "esp32-station"
    return out


def _snapshot() -> dict | None:
    snap = _read_json(LATEST)
    if not snap:
        return None
    try:
        generated = datetime.fromisoformat(snap["generated_at"])
        if generated.tzinfo is None:
            generated = generated.replace(tzinfo=TZ)
        age_min = (datetime.now(TZ) - generated.astimezone(TZ)).total_seconds() / 60
        snap["age_minutes"] = round(age_min, 1)
        snap["stale"] = age_min > STALE_MINUTES
    except (KeyError, ValueError):
        snap["age_minutes"] = None
        snap["stale"] = True
    snap["location"] = {"name": PUBLIC_LOCATION_NAME}
    if "sensor" in snap:
        snap["sensor"] = _sanitize_sensor(snap.get("sensor"))
    return snap


def _status() -> dict:
    return _read_json(STATUS) or {"ok": False, "error": "refresh.py has not run yet"}


def _num(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


@app.get("/")
def index():
    snap = _snapshot()
    return render_template(
        "index.html",
        snapshot=snap,
        status=_status(),
        station_name=PUBLIC_LOCATION_NAME,
        stale=(snap or {}).get("stale", True),
    )


@app.get("/api/forecast")
def api_forecast():
    snap = _snapshot()
    if snap is None:
        return jsonify({"ok": False, "error": "Forecast snapshot not generated yet"}), 503
    return jsonify({"ok": True, **snap})


@app.get("/api/health")
def api_health():
    snap = _snapshot()
    status = _status()
    try:
        runs = store.run_count(DB)
    except Exception:
        runs = None
    healthy = bool(status.get("ok")) and snap is not None and not snap.get("stale", True)
    return jsonify({
        "ok": healthy,
        "service": "raincast",
        "time": datetime.now(TZ).isoformat(timespec="seconds"),
        "snapshot_age_minutes": (snap or {}).get("age_minutes"),
        "model": (snap or {}).get("model", {}).get("version"),
        "last_refresh": status,
        "runs": runs,
    }), (200 if healthy else 503)


@app.get("/api/reading")
def api_latest_reading():
    try:
        row = store.latest_reading(DB)
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500
    return jsonify({"ok": True, "reading": _sanitize_sensor(row)})


@app.post("/api/reading")
def api_add_reading():
    if TOKEN and request.headers.get("X-Rain-Token", "") != TOKEN:
        return jsonify({"ok": False, "error": "invalid token"}), 401

    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({"ok": False, "error": "JSON body required"}), 400

    temperature = _num(body.get("temperature", body.get("temp")))
    humidity = _num(body.get("humidity", body.get("rh")))
    pressure = _num(body.get("pressure", body.get("pres")))
    if temperature is None or humidity is None or pressure is None:
        return jsonify({"ok": False,
                        "error": "temperature / humidity / pressure required"}), 400
    if not (-50 <= temperature <= 60):
        return jsonify({"ok": False, "error": "temperature out of range"}), 400
    if not (0 <= humidity <= 100):
        return jsonify({"ok": False, "error": "humidity out of range"}), 400
    if not (800 <= pressure <= 1100):
        return jsonify({"ok": False, "error": "pressure out of range"}), 400

    rain = body.get("rain")
    if rain is not None:
        rain = 1 if bool(rain) else 0

    reading = {
        "ts": body.get("ts"),
        "temperature": round(temperature, 2),
        "humidity": round(humidity, 1),
        "pressure": round(pressure, 2),
        "rain": rain,
        "source": (body.get("source") or "esp32-station")[:40],
    }
    try:
        row_id = store.add_reading(DB, reading)
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500
    return jsonify({"ok": True, "id": row_id, "stored": reading})


@app.get("/api/readings")
def api_readings():
    hours = request.args.get("hours", default=24, type=int)
    hours = max(1, min(hours, 24 * 30))
    try:
        rows = store.recent_readings(DB, hours=hours)
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500
    return jsonify({"ok": True, "hours": hours, "count": len(rows), "readings": rows})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8002, debug=False)
