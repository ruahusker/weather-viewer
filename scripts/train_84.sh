#!/usr/bin/env bash
# Finite continuation fits with new weights and validation for hours 61–84.
set -euo pipefail
cd "$(dirname "$0")/.."
export WX_PLAINS_DOMAIN=conus WX_PLAINS_CORE_HOURS=84
export WX_PLAINS_TRAIN_DEVICE=${WX_PLAINS_TRAIN_DEVICE:-mps}
export PYTORCH_ENABLE_MPS_FALLBACK=0
py=${PLAINS_PYTHON:-data/plains/env/bin/python}
case "${1:-}" in
  full)
    member=1
    params=(--upstream --start 2014-01-01 --steps 12000 --check 500 --average 240
      --rate .00032 --queries 56 --dropout .13 --seed 84247)
    ;;
  # The first warm start reached its best validation score early. Slow
  # the subsequent fits to preserve useful short-lead representations.
  adv)
    member=2
    params=(--adaptive --start 2017-01-01 --steps 12000 --check 500 --average 720
      --rate .000090 --queries 56 --dropout .125 --seed 84973)
    ;;
  third)
    member=3
    params=(--adaptive --evolve --depth 2 --start 2014-01-01 --steps 13500 --check 540
      --average 810 --rate .000072 --queries 60 --dropout .12 --seed 84543)
    ;;
  *) echo "Usage: $0 full|adv|third [--continue-run]" >&2; exit 1 ;;
esac
dest=long84_$1
init=(--regional-source "data/plains/conus/releases/fart-conus-v2a/member-$member.pt")
if [[ ${2:-} == --continue-run ]]; then
  init=(--continue-run)
elif [[ $# != 1 || -d data/plains/conus/training/$dest ]]; then
  echo 'Use --continue-run for the same fit' >&2
  exit 1
fi
exec "$py" -um pipeline.plains.training "$dest" "${init[@]}" "${params[@]}" \
  --size 12 --validation 384 --split 2025-01-01 --end 2026-01-01
