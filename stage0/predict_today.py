"""
Forward Validation CLI -- Run Live GFS + LightGBM Inference Without Training.

Usage:
    python stage0/predict_today.py
"""
from __future__ import annotations

import csv
import os
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "rain_site"))

import live  # noqa: E402

MODEL_DIR = ROOT / "models" / "rain_v1_1h_deploy"
LOG = ROOT / "stage0" / "data" / "predictions_log.csv"
TZ = ZoneInfo(os.environ.get("RAIN_TZ", "Asia/Shanghai"))

CSV_FIELDS = ["logged_at", "target_time", "probability", "level", "model_version",
              "gfs_precip_now", "temperature", "humidity", "pressure"]


def main() -> None:
    model = live.Model(MODEL_DIR)
    print(f"Model   : {model.version} ({model.meta.get('n_trees')} trees, "
          f"features sha={str(model.meta.get('features_sha256'))[:12]}...)")

    fc = live.fetch_forecast()
    snap = live.build_snapshot(fc, model)

    now, cur = snap["now"], snap["current"]
    print(f"Station : {snap['location']['name']}")
    print(f"Generated: {snap['generated_at']} (fetched {snap['source']['fetched_at']})")
    print(f"GFS Now : {now['temperature']} C  RH {now['humidity']:.0f}%  "
          f"{now['pressure']} hPa (3h {now['pressure_trend_3h']:+.1f})  "
          f"{now['wind_dir']} {now['wind_speed']} m/s  Cloud {now['cloud']:.0f}%")
    print()
    print(f"Next 1h rain prob: {cur['probability']:.1%} -> {cur['level']['label']}")
    print(f"  {cur['level']['advice']}")
    print()
    print("Next 6 hours:")
    for s in snap["series"][:6]:
        print(f"  {s['label']}  {s['probability']:6.1%}  GFS QPF {s['qpf']:.1f} mm  {s['phase_label']}")
    print()
    print(f"Peak next 12h: {snap['summary']['max_12h']:.1%}")
    if snap["summary"]["next_alert"]:
        print(f"First alert ({cur['alert_threshold']:.0%}): {snap['summary']['next_alert']['time']}")
    else:
        print(f"No alerts expected within next 12h (>= {cur['alert_threshold']:.0%})")

    LOG.parent.mkdir(parents=True, exist_ok=True)
    new = not LOG.exists()
    with LOG.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        w.writerow({
            "logged_at": datetime.now(TZ).isoformat(timespec="seconds"),
            "target_time": cur["target_time"],
            "probability": f"{cur['probability']:.4f}",
            "level": cur["level"]["key"],
            "model_version": model.version,
            "gfs_precip_now": now["precip_now"],
            "temperature": now["temperature"],
            "humidity": now["humidity"],
            "pressure": now["pressure"],
        })
    print(f"\nAppended log -> {LOG}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n[FAIL] {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
