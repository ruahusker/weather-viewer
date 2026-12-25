#!/usr/bin/env bash
# Reproduce finite, independent stages of the national observation-only fit.
# Selection ends in 2025. Only frozen candidates are evaluated in 2026.
# This utility does not publish forecasts or change active weights.
set -euo pipefail
cd "$(dirname "$0")/.."
export WX_PLAINS_DOMAIN=conus
if [[ $(uname -s) == Darwin ]]; then
    export WX_PLAINS_TRAIN_DEVICE=${WX_PLAINS_TRAIN_DEVICE:-mps}
    export PYTORCH_ENABLE_MPS_FALLBACK=0
fi
resume=()
if [[ ${2:-} == --continue-run ]]; then
    resume=(--continue-run)
elif [[ -n ${2:-} && ${1:-} != package ]]; then
    echo "Expected a stage and optional --continue-run" >&2
    exit 2
fi
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
export MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=33554432
py=${PLAINS_PYTHON:-data/plains/env/bin/python}
if [[ ! -x $py ]]; then py=.venv/bin/python; fi
prefix=${PLAINS_PREFIX-rebuild_}
if [[ ! $prefix =~ ^[A-Za-z0-9_]*$ ]]; then
    echo 'Invalid checkpoint prefix' >&2
    exit 1
fi
fit=data/plains/conus/training/$prefix
a=${fit}strict18
p=${fit}blend
columns=${fit}vertical
cloud=${fit}cloud/thermal.pt
tracking=${fit}track/production/tracking.pt
members=("${fit}full/best.pt" "${fit}adv/best.pt" "${fit}third/best.pt")
base=(--terrain "$p/terrain.npy" --calibration "$p/calibration.npz")
dev=(--start 2025-01-03 --end 2026-01-01 --selection)
test_dates=(--start 2026-01-01 --end 2026-12-20)
prev=("$a/best.pt" --terrain "$a/terrain.npy" --calibration "$a/calibration.npz")
# Use identical start times for the independent surface and profile checks.
stride=29
reference=${PLAINS_REFERENCE_DIR:-data/plains/conus/training/launch1}

plains_run() {
    local module=$1
    shift
    "$py" -um "pipeline.plains.$module" "$@"
}

fit_surface() {
    local name=$1
    shift
    local init=(--regional-source "data/plains/training/$name/best.pt")
    if [[ ${resume[0]:-} == --continue-run ]]; then
        init=(--continue-run)
    elif [[ -e "${fit}$name/latest.pt" || -e "${fit}$name/best.pt" ]]; then
        echo "Use --continue-run to resume or a fresh PLAINS_PREFIX to rebuild" >&2
        exit 1
    fi
    plains_run training "$prefix$name" "${init[@]}" "$@"
}

plains_selection() {
    plains_run reforecast "$p/replay" "${members[@]}" "${base[@]}" --start 2025-01-03 --end 2025-12-31 --selection
}

plains_evaluation() {
    plains_run reforecast "$p/test_replay" "${members[@]}" "${base[@]}" --start 2026-01-03 --end 2026-12-20
}

plains_snow_samples() {
    local name=$1 mode
    shift
    for mode in sparse full; do
        plains_run snow_cases "$p/$name-$mode" "${members[@]}" "${base[@]}" --mode "$mode" "$@"
    done
}

case ${1:-help} in
  history)
    plains_run national_history catalog
    plains_run national_history surface --first 2014 --last 2025
    plains_run national_history upper
    plains_run phase_data --first 2020 --last 2025
    plains_run column_data
    plains_run buoys --first 2020 --last 2025
    ;;
  test-history)
    plains_run national_history surface --first 2026 --last 2026
    plains_run phase_data --first 2026 --last 2026
    plains_run buoys --first 2026 --last 2026
    ;;
  cwop-history)
    "$py" -u -c 'import logging
from pipeline.plains import cwop_data
logging.basicConfig(level=logging.INFO)
for year in (2025, 2026):
    for lag in (0, 3):
        cwop_data.archive(year, lag)'
    ;;
  snow-history)
    plains_run daily_reports
    plains_run cooperative
    ;;
  doppler-history)
    plains_run doppler_data 2025
    plains_run doppler_data 2026
    ;;
  radar|abi)
    plains_run "${1}_history" --end 2026-12-20
    if [[ $1 == radar ]]; then
        plains_run radar_history --end 2026-12-20 --overnight
    fi
    ;;
  flashes) plains_run lightning --end 2026-12-20 ;;
  clouds) plains_run cloud_cases --first 2020-04-01 --end 2026-12-20 ;;
  gust-history) plains_run gust_archive --first 2020 --last 2026 --sites 248 ;;
  terrain)
    mkdir -p "$a" "${fit}full"
    plains_run interpolation "$a/terrain.npy" --split 2019-01-01 --stride 27
    plains_run interpolation "${fit}full/terrain.npy" --stride 17
    ;;
  adv)
    fit_surface adv --start 2017-01-01 --adaptive \
      --steps 20400 --check 600 --average 270 --rate .00047 \
      --queries 56 --size 12 --validation 384 --dropout .125 --seed 5973
    ;;
  full)
    fit_surface full --start 2014-01-01 --upstream \
      --steps 20400 --check 600 --average 255 --rate .00049 \
      --queries 56 --size 12 --validation 384 --dropout .13 --seed 5247
    ;;
  third)
    fit_surface third --start 2014-01-01 --adaptive --evolve --depth 2 \
      --steps 22500 --check 750 --average 260 --rate .00044 \
      --queries 60 --size 12 --validation 384 --dropout .12 --seed 8543
    ;;
  strict18)
    fit_surface strict18 --start 2014-01-01 --split 2019-01-01 --end 2020-01-01 --upstream \
      --steps 15000 --check 600 --average 230 --rate .00053 \
      --queries 52 --size 12 --validation 360 --dropout .12 --seed 7926
    ;;
  air-a)
    plains_run train_air ${resume[@]+"${resume[@]}"} "${fit}air_a" --steps 21600 --size 16 --seed 9457 --interval 900 \
      --rate .0021 --width 72 --dropout .075
    ;;
  air-b)
    plains_run train_air ${resume[@]+"${resume[@]}"} "${fit}air_b" --steps 24300 --size 16 --seed 45793 --interval 900 \
      --rate .0019 --width 96 --dropout .11 --moisture
    ;;
  air-c)
    plains_run train_air ${resume[@]+"${resume[@]}"} "${fit}air_c" --steps 30000 --size 16 --seed 99357 --interval 1000 \
      --rate .0018 --width 112 --dropout .105 --moisture --gradients
    ;;
  air-d)
    plains_run train_air ${resume[@]+"${resume[@]}"} "${fit}air_d" --steps 30600 --size 16 --seed 20637 --interval 1020 \
      --rate .00175 --width 112 --dropout .105 --moisture --gradients --layers --steering
    ;;
  vertical) plains_run train_columns "$columns" ;;
  anchor)
    plains_run verification "$a/best.pt" --out "$a/holdout" --start 2019-01-01 --end 2020-01-01 --stride 23
    plains_run calibration "$a/holdout.npz" "$a/calibration.npz" --local --validate "$a/cv.json"
    ;;
  replay)
    plains_run reforecast "$a/replay" "${prev[@]}" --start 2020-04-01 --end 2025-01-01
    ;;
  calibrate)
    mkdir -p "$p"
    cp "${fit}full/terrain.npy" "$p/terrain.npy"
    plains_run verification "${members[@]}" --terrain "$p/terrain.npy" --out "$p/holdout" --stride 17 --save-air
    plains_run calibration "$p/holdout.npz" "$p/calibration.npz" --local --validate "$p/cv.json"
    ;;

  ground) plains_run ground --first 2020 --last 2025 ;;
  hydro-history)
    plains_run precip_cases "$a/replay" "$a/hydro" "$a/best.pt" --stride 17
    ;;
  snow-cases)
    plains_run snow_cases "$a/pack" "${prev[@]}" --mode train --start 2020-01-01 --end 2025-01-01
    ;;
  cloud) plains_run train_cloud "$cloud" --cache-only ;;
  select-cwop)
    plains_run train_cwop --members "${members[@]}" "${base[@]}" --out "$p/cwop.json"
    ;;
  test-cwop)
    plains_run train_cwop --members "${members[@]}" "${base[@]}" --out "$p/cwop.json" --test
    ;;
  pack-sensors) plains_run pack_sensors --end 2026-01-01 ;;
  image-history) plains_run fusion_data "$a/replay" "$a/images" ;;
  select-sensors)
    plains_run fusion_data "$p/replay" "$p/images" --selection
    plains_run train_sensor "$a/images" "$p/fusion" --selection "$p/images"
    plains_run train_strength "$p/images" "$p/fusion" --source "$a/images"
    ;;
  daily-history)
    plains_run daily_pairs "$a/daily" "$a/best.pt" --terrain "$a/terrain.npy" --calibration "$a/calibration.npz" \
      --start 2020-01-01 --end 2025-01-01
    ;;
  range-history)
    plains_run range_samples "$a/replay" "$a/ranges.npy"
    ;;
  tracking)
    plains_run train_tracking "$(dirname "$tracking")" --steps 2400 --size 12 --refresh
    ;;
  select-air)
    plains_run blend_air "$p/holdout.npz" "$p/air.pt" "${fit}air_a/best.pt" "${fit}air_b/best.pt" \
      "${fit}air_c/best.pt" "${fit}air_d/best.pt"
    plains_run train_layers "${members[@]}" "${base[@]}" --air "$p/air.pt" --out "$p/layers.npz"
    ;;
  select-doppler)
    plains_run doppler_cases 2025 "$p/radial.npz" "${members[@]}" "${base[@]}" --air "$p/air.pt" --layers "$p/layers.npz"
    plains_run verify_doppler "$p/radial.npz" "$p/doppler.npz"
    ;;
  test-doppler)
    plains_run doppler_cases 2026 "$p/test_radial.npz" "${members[@]}" "${base[@]}" --air "$p/air.pt" --layers "$p/layers.npz"
    plains_run verify_doppler "$p/test_radial.npz" "$p/doppler.npz" --test "$p/doppler.json"
    ;;
  distribution)
    plains_run daily_pairs "$p/daily" "${members[@]}" "${base[@]}" --start 2025-01-03 --end 2026-01-01 --selection
    plains_run train_daily "$a/daily" "$p/fusion" --selection "$p/daily"
    ;;
  select-window)
    plains_run train_echo_window "$a/replay" "$p/replay" "$p/fusion/echo_window.pt"
    ;;
  select-ceiling)
    plains_run ceiling_samples "$a/replay" "$a/sky.npy"
    plains_run ceiling_samples "$p/replay" "$p/sky.npy" --selection
    plains_run train_ceiling "$p/ceiling.npz" "$a/sky.npy" "$p/ceiling-selection.json" --selection "$p/sky.npy"
    ;;
  test-ceiling)
    plains_run ceiling_samples "$p/test_replay" "$p/sky-test.npy"
    plains_run train_ceiling "$p/ceiling.npz" "$p/sky-test.npy" "$p/ceiling.test.json" \
      --verify "$a/sky.npy" "$p/sky.npy"
    ;;
  water-samples)
    plains_run water_samples 2020 2021 2022 2023 2024 2025 2026
    ;;
  water-replay)
    plains_run water_replay "$p/water-replay.npy" "${members[@]}" "${base[@]}" \
      --snow "$p/fusion/snow.pt" "${test_dates[@]}"
    ;;
  select-water)
    plains_run train_snow_water "$p/water.npz"
    ;;
  test-water)
    plains_run train_snow_water "$p/water.npz" --test "$p/water-replay.npy"
    ;;
  select-ranges)
    plains_run range_samples "$p/replay" "$p/ranges.npy" --selection
    plains_run train_ranges "$a/ranges.npy" "$p/ranges.npy" "$p/ranges.npz"
    ;;
  selection)
    plains_selection
    ;;
  select-precip)
    plains_selection
    plains_run precip_cases "$p/replay" "$p/hydro" "${members[@]}" --stride 17 --selection
    plains_run train_precip "$a/hydro" "$p/fusion/precip.pt" --selection "$p/hydro"
    ;;
  select-ground)
    plains_selection
    plains_run train_ground "$a/replay" "$p/ground.npz" --selection "$p/replay"
    ;;
  select-gusts)
    plains_run train_gusts "$a/hydro" "$p/fusion/gusts.pt" --selection "$p/hydro"
    ;;
  select-phase)
    plains_run train_phase "$a/hydro" "$p/fusion/phase.npz" --selection "$p/hydro" --images "$a/images" "$p/images"
    ;;
  select-immediate)
    plains_run train_immediate "$a/replay" "$p/replay" "$p/immediate.npz"
    ;;
  select-ocean)
    plains_run train_ocean "$a/replay" "$p/replay" "$p/ocean.npz"
    ;;
  select-residual)
    plains_run train_response "$a/hydro" "$p/fusion/residual.pt" --selection "$p/hydro"
    ;;
  select-snow)
    plains_snow_samples pack --start 2025-01-03 --end 2026-01-01 --selection
    plains_run train_snow "$p/pack-sparse" "$p/pack-full" "$p/fusion/snow.pt" --source "$a/pack"
    ;;
  test-live)
    # These files are the frozen members and calibration used in the initial
    # national releases. Do not follow a changing production symlink.
    plains_run verification "$reference/full.pt" "$reference/adv.pt" "$reference/third.pt" \
      --terrain "$reference/terrain.npy" "${test_dates[@]}" --stride "$stride" --all-hours --out "$reference/test"
    plains_run calibration "$reference/test.npz" "$reference/calibration.npz" \
      --test "$reference/core.json" --pairs "$reference/loss.npz"
    ;;
  test-core)
    plains_run ground --first 2026 --last 2026
    plains_run verification "${members[@]}" --terrain "$p/terrain.npy" "${test_dates[@]}" \
      --stride "$stride" --all-hours --out "$p/test"
    plains_run calibration "$p/test.npz" "$p/calibration.npz" --test "$p/core.json" --pairs "$p/core_loss.npz"
    ;;
  test-joint)
    plains_run verify_joint "$p/test.npz" "${members[@]}" "${base[@]}" --response "$p/ground.npz" \
      --precip "$p/fusion/precip.pt" --residual "$p/fusion/residual.pt" --marine "$p/ocean.npz" \
      --recent "$p/immediate.npz" --ranges "$p/ranges.npz" --replay "$p/test_replay" --out "$p/joint.json" \
      --pairs "$p/joint_loss.npz"
    ;;
  compare)
    plains_run compare_versions "$reference/loss.npz" "$p/core_loss.npz" "$p/core_comparison.json"
    plains_run compare_versions "$reference/loss.npz" "$p/joint_loss.npz" "$p/joint_comparison.json"
    ;;
  test-reference)
    plains_run verify_reference --stride "$stride" "${members[@]}" "${base[@]}" "${test_dates[@]}" \
      --out "$p/reference.json" --pairs "$p/reference_loss.npz"
    ;;
  test-columns)
    plains_run train_columns "$columns" --first 2026-01-01 --end 2026-12-20 --test "$p/vertical.json"
    plains_run verify_columns --stride "$stride" "${members[@]}" "${base[@]}" "${test_dates[@]}" \
      --vertical "$columns/vertical.npz" --air "$p/air.pt" --layers "$p/layers.npz" --out "$p/columns.json" \
      --pairs "$p/column_loss.npz"
    ;;
  test-live-columns)
    plains_run verify_columns --stride "$stride" "$reference/full.pt" "$reference/adv.pt" "$reference/third.pt" \
      --terrain "$reference/terrain.npy" --calibration "$reference/calibration.npz" "${test_dates[@]}" \
      --vertical "$reference/vertical.npz" --air "$reference/air.pt" --layers "$reference/layers.npz" \
      --out "$reference/columns_matched.json" --pairs "$reference/column_loss.npz"
    ;;
  compare-columns)
    plains_run compare_columns "$reference/column_loss.npz" "$p/column_loss.npz" "$p/column_comparison.json"
    ;;
  test-distribution)
    plains_run daily_pairs "$p/test_daily" "${members[@]}" "${base[@]}" "${test_dates[@]}"
    plains_run train_daily "$p/test_daily" "$p/fusion" --test "$p/daily.json"
    ;;
  test-window)
    plains_run verify_echo_window "$p/fusion/echo_window.pt" "$p/test.npz" "$p/test_replay" \
      "$p/calibration.npz" "$p/fusion" --out "$p/echo_window.json"
    ;;
  test-motion)
    plains_run verify_motion "${test_dates[@]}" --out "$p/motion.json" --cloud "$cloud" --tracking "$tracking"
    ;;
  evaluation)
    plains_evaluation
    ;;
  test-precip)
    plains_evaluation
    plains_run precip_cases "$p/test_replay" "$p/test_hydro" "${members[@]}" --stride 17
    plains_run train_precip "$p/test_hydro" "$p/fusion/precip.pt" --test "$p/precip.json"
    ;;
  test-snow)
    plains_run ground --first 2026 --last 2026
    plains_snow_samples test_pack "${test_dates[@]}"
    plains_run train_snow "$p/test_pack-sparse" "$p/test_pack-full" "$p/fusion/snow.pt" --test "$p/snow.json"
    ;;
  test-winter)
    # Evaluate a frozen release, never a live link that might advance mid-test.
    name=${PLAINS_WINTER_RELEASE:-fart-conus-core-1-maps1}
    [[ $name =~ ^[A-Za-z0-9_-]+$ ]] || exit 2
    plains_run winter_replay "data/plains/conus/releases/$name" "$p/winter-$name"
    ;;
  test-gusts)
    plains_run train_gusts "$p/test_hydro" "$p/fusion/gusts.pt" --test "$p/gusts.json"
    ;;
  test-phase)
    plains_run train_phase "$p/test_hydro" "$p/fusion/phase.npz" --test "$p/phase.json" --images "$p/test_images"
    ;;
  test-ground)
    plains_run ground --first 2026 --last 2026
    plains_evaluation
    plains_run train_ground "$p/test_replay" "$p/ground.npz" --test "$p/ground.json"
    ;;
  test-sensors)
    plains_run pack_sensors "${test_dates[@]}"
    ;;
  test-images)
    plains_run fusion_data "$p/test_replay" "$p/test_images"
    plains_run train_sensor "$p/test_images" "$p/fusion" --test "$p/sensors.json"
    plains_run train_strength "$p/test_images" "$p/fusion" --test "$p/strength.json"
    ;;
  test-feedback)
    plains_run verify_feedback "$p/test_replay" "$p/feedback.json" --stride 23 --recent "$p/immediate.npz"
    ;;
  test-online)
    # Both sides receive the selected short-term response and local adaptation.
    plains_run verify_online "$p/test_replay" "$p/online.json" --first 2026-02-01 --end 2026-12-19 \
      --stride 73 --recent "$p/immediate.npz" --device "${WX_PLAINS_TRAIN_DEVICE:-cpu}"
    ;;
  package)
    name=${2:?Give the new release a unique name}
    activity=()
    if [[ ${WX_PLAINS_SHORT_FLASH:-0} == 1 ]]; then
      activity=(--flash-check "$p/flash_short.test.json")
    fi
    "$py" - "$p" <<'PY'
import json
import sys
from pathlib import Path

from pipeline.plains.compare_versions import verified_change

folder = Path(sys.argv[1])
report = json.loads((folder / 'joint.json').read_text())
report['comparison'] = verified_change(report, json.loads((folder / 'joint_comparison.json').read_text()))
report['core'] = json.loads((folder / 'core.json').read_text())
for key in ('sensors', 'strength', 'daily', 'vertical', 'columns', 'reference', 'motion', 'feedback', 'precip', 'ground', 'snow', 'gusts', 'doppler', 'phase', 'echo_window'):
    report[key] = json.loads((folder / f'{key}.json').read_text())
report['cwop'] = json.loads((folder / 'cwop.test.json').read_text())
(folder / 'report.json').write_text(json.dumps(report, allow_nan=False, indent=2))
PY
    plains_run release "$name" "${members[@]}" "${base[@]}" --report "$p/report.json" \
      --sensors "$p/fusion" --vertical "$columns/vertical.npz" --daily "$p/fusion/daily.pt" --cloud "$cloud" --tracking "$tracking" \
      --gusts "$p/fusion/gusts.pt" --residual "$p/fusion/residual.pt" --cwop "$p/cwop.json" --doppler "$p/doppler.npz" \
      --phase "$p/fusion/phase.npz" --ocean "$p/ocean.npz" --immediate "$p/immediate.npz" \
      --echo-window "$p/fusion/echo_window.pt" --ranges "$p/ranges.npz" --ceiling "$p/ceiling.npz" \
      --water "$p/water.npz" "${activity[@]}" \
      --air "$p/air.pt" --layers "$p/layers.npz" --precip "$p/fusion/precip.pt" --ground "$p/ground.npz" --snow "$p/fusion/snow.pt"
    ;;
  help)
    echo "Usage: $0 STAGE [--continue-run | release-name]"
    echo "List stages with: grep -E '^  [a-z0-9|-]+[)]' $0"
    ;;
  *) echo "Unknown training stage" >&2; exit 2 ;;
esac
