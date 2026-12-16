"""
Scheduled Snapshot Refresher -- Invoked every 10 minutes via systemd timer.

Pipeline:
    Fetch GFS forecasts -> compute features -> run models
      -> write data/latest.json (atomic replace)
      -> persist snapshot + hourly series in SQLite
      -> write data/status.json (health check probe target)

Resilience Design:
    Refresh failures never disrupt the web dashboard. Existing snapshots remain
    viewable while status.json surfaces diagnostic error context and triggers the
    stale banner on the UI.

Usage:
    RAIN_HOME=/var/www/rain python refresh.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import live
import store

TZ = ZoneInfo(os.environ.get("RAIN_TZ", "Asia/Shanghai"))
HOME = Path(os.environ.get("RAIN_HOME", Path(__file__).resolve().parent))
DATA = HOME / "data"
DB = DATA / "rain.db"
LATEST = DATA / "latest.json"
STATUS = DATA / "status.json"


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def main() -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    store.init_db(DB)
    started = datetime.now(TZ)
    try:
        model = live.Model(HOME / "model")
        now_model = None
        now_dir = HOME / "model_now"
        if (now_dir / "model.txt").exists():
            now_model = live.Model(now_dir)

        fusion_model = None
        fusion_dir = HOME / "model_fusion"
        if (fusion_dir / "correction.txt").exists():
            try:
                fusion_model = live.FusionModel(fusion_dir)
            except Exception as exc:
                print(f"[WARN] Failed to load fusion model: {type(exc).__name__}: {exc}",
                      file=sys.stderr)

        fc = live.fetch_forecast()

        # Non-fatal grid degradation: emit base 1h forecast even if 5x5 grid API fails
        grid = None
        if now_model is not None:
            try:
                grid = live.fetch_grid()
            except Exception as exc:
                print(f"[WARN] Spatial grid fetch failed; skipping nowcast: {type(exc).__name__}: {exc}",
                      file=sys.stderr)

        sensor = store.latest_reading(DB)
        readings = store.recent_readings(DB, hours=6)
        snapshot = live.build_snapshot(
            fc, model, sensor=sensor, grid=grid, now_model=now_model,
            readings=readings, fusion_model=fusion_model)
        _write_atomic(LATEST, json.dumps(snapshot, ensure_ascii=False, indent=2))
        run_id = store.add_run(DB, snapshot)
        fusion = snapshot.get("fusion") or {}
        _write_atomic(STATUS, json.dumps({
            "ok": True,
            "at": started.isoformat(timespec="seconds"),
            "duration_s": round((datetime.now(TZ) - started).total_seconds(), 2),
            "run_id": run_id,
            "current_p": snapshot["current"]["probability"],
            "nowcast_p": (snapshot.get("nowcast") or {}).get("probability"),
            "fusion_p": fusion.get("local"),
            "fusion_available": fusion.get("available"),
            "phase": (snapshot.get("phase") or {}).get("label"),
            "fetched_at": snapshot["source"]["fetched_at"],
        }, ensure_ascii=False, indent=2))
        nc = snapshot.get("nowcast") or {}
        print(f"[OK] run={run_id} 1h={snapshot['current']['probability']:.1%} "
              f"now={nc.get('probability', float('nan')):.1%} "
              f"fusion={fusion.get('local', float('nan')):.1%} "
              f"phase={(snapshot.get('phase') or {}).get('label')} snapshot={LATEST}")
        return 0
    except Exception as exc:
        _write_atomic(STATUS, json.dumps({
            "ok": False,
            "at": started.isoformat(timespec="seconds"),
            "error": f"{type(exc).__name__}: {exc}",
        }, ensure_ascii=False, indent=2))
        print(f"[FAIL] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
