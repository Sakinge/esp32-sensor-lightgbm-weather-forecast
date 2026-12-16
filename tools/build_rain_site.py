"""
Build a deployable RainCast release tarball after verifying feature parity.

Usage:
    python tools/build_rain_site.py

Output:
    dist/rain_site.tar.gz   (extract on server with --strip-components=1)

Design Rationale:
1. Production inference MUST use the exact features.py used during training.
   This script enforces SHA256 identity before packaging so silent
   training-serving skew cannot reach production.
2. Runtime directories (data/, venv/, __pycache__) are excluded so deployments
   never overwrite live SQLite databases or cached snapshots.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "rain_site"
STAGE0 = ROOT / "stage0"
MODELS = ROOT / "models" / "rain_v1_1h_deploy"
MODELS_NOW = ROOT / "models" / "rain_now_v1_deploy"
DIST = ROOT / "dist"
TARBALL = DIST / "rain_site.tar.gz"

MODEL_FILES = ["model.txt", "features.json", "calibrator.json", "meta.json"]
EXCLUDE_DIRS = {"data", "venv", ".venv", "__pycache__", ".pytest_cache", ".mypy_cache"}
EXCLUDE_SUFFIX = {".pyc", ".pyo", ".log"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    # 1. Verify model metadata matches stage0/features.py SHA256
    feat_sha = sha256(STAGE0 / "features.py")
    for model_dir in (MODELS, MODELS_NOW):
        meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
        if meta.get("features_sha256") != feat_sha:
            print(f"[FAIL] {model_dir.name} features_sha256 mismatches stage0/features.py:")
            print(f"  model.meta : {meta.get('features_sha256')}")
            print(f"  features.py: {feat_sha}")
            print("  -> Retrain the corresponding model before packaging.")
            return 1
        print(f"[OK] {meta['version']} feature hash verified ({feat_sha[:16]}...)")

    # 1b. Verify local residual fusion model matches the base 1h model version
    fusion_metrics = SITE / "model_fusion" / "metrics.json"
    fusion_correction = SITE / "model_fusion" / "correction.txt"
    if not fusion_metrics.exists() or not fusion_correction.exists():
        print("[FAIL] Missing rain_site/model_fusion/correction.txt or metrics.json")
        return 1
    fm = json.loads(fusion_metrics.read_text(encoding="utf-8"))
    base_meta = json.loads((MODELS / "meta.json").read_text(encoding="utf-8"))
    if fm.get("sha") != base_meta.get("features_sha256"):
        print("[FAIL] Local fusion model feature hash mismatches base 1h model")
        return 1
    if fm.get("trained_at") != base_meta.get("trained_at"):
        print("[FAIL] Local fusion model was not trained against current base 1h model")
        print(f"  fusion: {fm.get('trained_at')}")
        print(f"  base  : {base_meta.get('trained_at')}")
        return 1
    print(f"[OK] Local fusion model aligned with base model ({base_meta['trained_at']})")

    # 2. Sync shared feature module into rain_site
    shutil.copy2(STAGE0 / "features.py", SITE / "features.py")
    print("[OK] stage0/features.py -> rain_site/features.py")

    # 3. Sync exported models into rain_site
    for model_dir, site_name in ((MODELS, "model"), (MODELS_NOW, "model_now")):
        target = SITE / site_name
        target.mkdir(exist_ok=True)
        for name in MODEL_FILES:
            shutil.copy2(model_dir / name, target / name)
        meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
        print(f"[OK] {meta['version']} ({meta['n_trees']} trees) -> rain_site/{site_name}/")

    # 4. Build tarball excluding runtime state
    DIST.mkdir(exist_ok=True)
    if TARBALL.exists():
        TARBALL.unlink()

    files: list[Path] = []
    for path in sorted(SITE.rglob("*")):
        rel = path.relative_to(SITE)
        if any(part in EXCLUDE_DIRS for part in rel.parts):
            continue
        if path.is_file() and path.suffix in EXCLUDE_SUFFIX:
            continue
        if path.is_file():
            files.append(path)

    with tarfile.open(TARBALL, "w:gz") as tar:
        for path in files:
            rel = path.relative_to(SITE)
            tar.add(path, arcname=str(Path("raincast") / rel))

    size = TARBALL.stat().st_size
    print(f"[OK] {len(files)} files packaged -> {TARBALL} ({size / 1024:.1f} KB)")
    print(f"[OK] sha256 {sha256(TARBALL)[:16]}...")
    print("\nManifest:")
    for path in files:
        print(f"  {path.relative_to(SITE)}  ({path.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
