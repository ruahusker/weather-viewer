#!/usr/bin/env bash
# Run as the weather service user from a working WX Viewer checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD/data/plains
mkdir -p "$root" data/rendered/plains
venv=$root/env
base=$PWD/.venv/bin/python
if [[ ! -x "$base" ]]; then
  echo 'First install the viewer and requirements.txt in .venv' >&2
  exit 1
fi
if [[ ! -e "$venv" ]]; then
  "$base" -m venv "$venv"
  libs=$("$base" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
  path=$("$venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
  printf '%s\n' "$libs" >"$path/wx.pth"
fi
py=$venv/bin/python
if [[ ! -e "$root/active" ]]; then
  "$py" -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch==2.12.1+cpu'
  "$py" -m pip install -r requirements-plains.txt
  "$py" -m pipeline.plains.domain
fi
"$py" - <<'PY'
import json
import logging
from pathlib import Path

import cv2
import torch
import tzfpy
from pipeline.plains.archive import catalog
from pipeline.plains.domain import mask, terrain
from pipeline.plains.release import Release

logging.basicConfig(level=logging.INFO)
root = Path('data/plains')
if catalog() != json.loads(Path('pipeline/plains/sites.json').read_text()):
    raise RuntimeError("Local station order differs from the shipped training catalog")
if (root / 'active').exists():
    Release.load((root / 'active').resolve())
logging.info('PyTorch %s, OpenCV %s, %s cells in %s grid, US Central time zone %s',
             torch.__version__, cv2.__version__, mask().sum(), terrain().shape,
             tzfpy.get_tz(-96, 41))
PY
