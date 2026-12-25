#!/usr/bin/env bash
# Fit the extension corrections on 2025 reports and seal them before 2026 scoring.
set -euo pipefail
cd "$(dirname "$0")/.."
export WX_PLAINS_DOMAIN=conus WX_PLAINS_CORE_HOURS=84
unset WX_PLAINS_EXTENDED
py=${PLAINS_PYTHON:-data/plains/env/bin/python}
fit=data/plains/conus/training
home=$fit/long84
out=$home/bundle
parent=data/plains/conus/releases/fart-conus-v2a
case "${1:-}" in
  calibrate)
    "$py" - <<'PY'
import json
from pathlib import Path
for recipe,total in [('full',12000),('adv',12000),('third',13500)]:
    name=Path("data/plains/conus/training")/("long84_"+recipe)
    step=json.loads((name/'scores.jsonl').read_text().splitlines()[-1])
    if step["step"]!=total or step["steps"]!=total:
        raise ValueError("Fit unfinished")
PY
    mkdir -p "$out"
    cp "$fit/long84_full/best.pt" "$out/member-1.pt"
    cp "$fit/long84_adv/best.pt" "$out/member-2.pt"
    cp "$fit/long84_third/best.pt" "$out/member-3.pt"
    cp "$parent/terrain.npy" "$out/terrain.npy"
    "$py" -um pipeline.plains.verification "$out"/member-{1,2,3}.pt \
      --terrain "$out/terrain.npy" --start 2025-01-01 --end 2026-01-01 --stride 23 --out "$home/holdout"
    "$py" -um pipeline.plains.calibration "$home/holdout.npz" "$out/calibration.npz" \
      --local --validate "$home/cv.json"
    "$py" -um pipeline.plains.verify_long_range --development
    "$py" -um pipeline.plains.long_scores dev
    ;;
  verify)
    test -s "$home/join.json"
    "$py" -um pipeline.plains.verify_long_range
    "$py" -um pipeline.plains.long_scores test
    ;;
  *) echo "Usage: $0 calibrate|verify" >&2;exit 1;;
esac
