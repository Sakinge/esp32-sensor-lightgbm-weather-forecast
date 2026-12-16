"""
SQLite Persistence -- Device Sensor Telemetry, Forecast Snapshots, and Hourly Runs.

WAL mode allows concurrent Flask reads and refresh.py background writes with zero operational overhead.
"""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

TZ = ZoneInfo(os.environ.get("RAIN_TZ", "Asia/Shanghai"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS readings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT NOT NULL,
    received_at TEXT NOT NULL,
    temperature REAL,
    humidity    REAL,
    pressure    REAL,
    rain        INTEGER,
    source      TEXT,
    raw         TEXT
);
CREATE INDEX IF NOT EXISTS idx_readings_ts ON readings(ts);

CREATE TABLE IF NOT EXISTS runs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    generated_at  TEXT NOT NULL,
    model_version TEXT,
    current_p     REAL,
    payload       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_generated ON runs(generated_at);

CREATE TABLE IF NOT EXISTS predictions (
    run_id      INTEGER NOT NULL,
    target_time TEXT NOT NULL,
    probability REAL NOT NULL,
    qpf         REAL,
    PRIMARY KEY (run_id, target_time)
);
"""


def connect(db_path: str | Path) -> sqlite3.Connection:
    con = sqlite3.connect(str(db_path), timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    con.execute("PRAGMA busy_timeout=5000")
    return con


def init_db(db_path: str | Path) -> None:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with connect(db_path) as con:
        con.executescript(SCHEMA)


def _now() -> str:
    return datetime.now(TZ).isoformat(timespec="seconds")


def add_reading(db_path: str | Path, data: dict) -> int:
    """Insert one device sensor reading; defaults ts to server local time."""
    ts = data.get("ts") or _now()
    with connect(db_path) as con:
        cur = con.execute(
            "INSERT INTO readings(ts, received_at, temperature, humidity, pressure, rain, source, raw) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (ts, _now(), data.get("temperature"), data.get("humidity"),
             data.get("pressure"), data.get("rain"), data.get("source"),
             json.dumps(data, ensure_ascii=False)))
        return int(cur.lastrowid)


def latest_reading(db_path: str | Path) -> dict | None:
    with connect(db_path) as con:
        row = con.execute(
            "SELECT ts, received_at, temperature, humidity, pressure, rain, source "
            "FROM readings ORDER BY id DESC LIMIT 1").fetchone()
    return dict(row) if row else None


def recent_readings(db_path: str | Path, hours: int = 24, limit: int = 500) -> list[dict]:
    since = (datetime.now(TZ) - timedelta(hours=hours)).isoformat(timespec="seconds")
    with connect(db_path) as con:
        rows = con.execute(
            "SELECT ts, temperature, humidity, pressure, rain FROM readings "
            "WHERE ts >= ? ORDER BY ts DESC LIMIT ?", (since, limit)).fetchall()
    return [dict(r) for r in rows][::-1]


def add_run(db_path: str | Path, snapshot: dict) -> int:
    """Persist full JSON snapshot and hourly forecast rows; prunes records >30 days old."""
    series = snapshot.get("series", [])
    with connect(db_path) as con:
        cur = con.execute(
            "INSERT INTO runs(generated_at, model_version, current_p, payload) VALUES (?,?,?,?)",
            (snapshot.get("generated_at", _now()),
             (snapshot.get("model") or {}).get("version"),
             ((snapshot.get("current") or {}).get("probability")),
             json.dumps(snapshot, ensure_ascii=False)))
        run_id = int(cur.lastrowid)
        con.executemany(
            "INSERT OR REPLACE INTO predictions(run_id, target_time, probability, qpf) VALUES (?,?,?,?)",
            [(run_id, s.get("time"), s.get("probability"), s.get("qpf")) for s in series])
        cutoff = (datetime.now(TZ) - timedelta(days=30)).isoformat(timespec="seconds")
        con.execute(
            "DELETE FROM predictions WHERE run_id IN (SELECT id FROM runs WHERE generated_at < ?)",
            (cutoff,))
        con.execute("DELETE FROM runs WHERE generated_at < ?", (cutoff,))
    return run_id


def recent_runs(db_path: str | Path, limit: int = 72) -> list[dict]:
    with connect(db_path) as con:
        rows = con.execute(
            "SELECT id, generated_at, model_version, current_p FROM runs "
            "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


def run_count(db_path: str | Path) -> int:
    with connect(db_path) as con:
        return int(con.execute("SELECT COUNT(*) FROM runs").fetchone()[0])
