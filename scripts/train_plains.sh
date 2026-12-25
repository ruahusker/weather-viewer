#!/usr/bin/env bash
# Explicit, finite stages for reproducing a candidate. See docs/plains.md.
# No commands in this script deploy, promote, or restart any services.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=33554432
root=data/plains
py=$root/env/bin/python
prefix=${PLAINS_PREFIX-rebuild_}
if [[ ! $prefix =~ ^[A-Za-z0-9_]*$ ]]; then
    echo 'PLAINS_PREFIX must consist of letters, numbers or underscores' >&2
    exit 1
fi
fit=$root/training/$prefix
a=${fit}strict18
p=${fit}blend
columns=${fit}vertical_qc
cloud=${fit}cloud/thermal.pt
tracking=${fit}track/production/tracking.pt
members=("${fit}full/best.pt" "${fit}adv/best.pt" "${fit}third/best.pt")
base=(--terrain "$p/terrain.npy" --calibration "$p/calibration.npz")
test_dates=(--start 2026-01-01 --end 2026-12-20)

plains_run() {
    local module=$1
    shift
    "$py" -um "pipeline.plains.$module" "$@"
}

plains_fit() {
    local name=$1
    shift
    if [[ -e "${fit}${name}/latest.pt" ]]; then
        echo 'Existing checkpoints found. Choose a fresh PLAINS_PREFIX for a new candidate.' >&2
        exit 1
    fi
    local threads=3
    if [[ $name == third ]]; then threads=1; fi
    OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads plains_run training "${prefix}${name}" --size 16 "$@"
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
    plains_run archive balloons
    plains_run archive surface --newest 2026
    plains_run observations --newest 2026
    plains_run phase_data --first 2020 --last 2026
    plains_run column_data
    plains_run daily_reports
    plains_run cooperative
    plains_run interval_reports
    ;;
  radar|abi)
    plains_run "${1}_history" --end 2026-12-20
    if [[ $1 == radar ]]; then
        plains_run radar_history --end 2026-12-20 --overnight
    fi
    ;;
  flashes)
    plains_run lightning --end 2026-12-20
    ;;
  gust-history)
    plains_run gust_archive --first 2020 --last 2026
    ;;
  buoy-history)
    plains_run buoys --first 2020 --last 2026
    ;;
  clouds)
    plains_run cloud_cases --first 2020-04-01 --end 2026-12-20
    ;;
  roads)
    plains_run rwis
    plains_run train_roads "${fit}roads/response.npz"
    ;;
  rural)
    plains_run hads
    plains_run train_roads "${fit}rural/response.npz" --rural
    ;;
  anchor)
    mkdir -p "$a"
    plains_run interpolation "$a/terrain.npy" --split 2019-01-01 --stride 15
    plains_fit strict18 --upstream --split 2019-01-01 --end 2020-01-01 \
      --steps 30000 --queries 40 --check 1000 --validation 480 --rate .00125 --dropout .11 --seed 8729
    plains_run verification "$a/best.pt" --out "$a/holdout" --start 2019-01-01 --end 2020-01-01 --stride 11
    plains_run calibration "$a/holdout.npz" "$a/calibration.npz" --local --validate "$a/cv.json"
    ;;
  replay)
    prev=("$a/best.pt" --terrain "$a/terrain.npy" --calibration "$a/calibration.npz")
    plains_run reforecast "$a/replay" "${prev[@]}" --start 2020-04-01 --end 2025-01-01
    ;;
  daily-history)
    plains_run daily_pairs "$a/daily" "$a/best.pt" --terrain "$a/terrain.npy" --calibration "$a/calibration.npz" \
      --start 2020-01-01 --end 2025-01-01
    ;;
  range-history)
    plains_run range_samples "$a/replay" "$a/ranges.npy"
    ;;
  full)
    mkdir -p "${fit}full"
    plains_run interpolation "${fit}full/terrain.npy" --stride 15
    plains_fit full --upstream --average 350 --steps 47500 --queries 40 --check 950 \
      --validation 512 --rate .00125 --dropout .11 --seed 723
    ;;
  adv)
    plains_fit adv --adaptive --average 425 --steps 56000 --queries 46 --check 1000 \
      --validation 480 --rate .0012 --dropout .115 --seed 7529
    ;;
  third)
    plains_fit third --adaptive --evolve --depth 2 --average 400 --steps 48500 \
      --queries 40 --rate .0012 --check 970 --validation 512 --seed 87251 --dropout .115
    ;;
  calibrate)
    mkdir -p "$p"
    cp "${fit}full/terrain.npy" "$p/terrain.npy"
    plains_run verification "${members[@]}" --terrain "$p/terrain.npy" --out "$p/holdout" --stride 13 --save-air
    plains_run calibration "$p/holdout.npz" "$p/calibration.npz" --local --validate "$p/cv.json"
    ;;
  auxiliary)
    plains_run train_columns "$columns"
    plains_run train_cloud "$cloud"
    ;;
  tracking)
    plains_run train_tracking "$(dirname "$tracking")" --steps 2400 --size 12 --refresh
    ;;
  air)
    plains_run train_air "${fit}air_a" --steps 21600 --size 16 --seed 9457 --interval 900 \
      --rate .0021 --width 72 --dropout .075
    plains_run train_air "${fit}air_b" --steps 24300 --size 16 --seed 45793 --interval 900 \
      --rate .0019 --width 96 --dropout .11 --moisture
    plains_run train_air "${fit}air_c" --steps 30000 --size 16 --seed 99357 --interval 1000 \
      --rate .0018 --width 112 --dropout .105 --moisture --gradients
    plains_run train_air "${fit}air_d" --steps 30600 --size 16 --seed 20637 --interval 1020 \
      --rate .00175 --width 112 --dropout .105 --moisture --gradients --layers --steering
    ;;
  select-air)
    plains_run blend_air "$p/holdout.npz" "$p/air.pt" "${fit}air_a/best.pt" "${fit}air_b/best.pt" \
      "${fit}air_c/best.pt" "${fit}air_d/best.pt"
    plains_run train_layers "${members[@]}" "${base[@]}" --air "$p/air.pt" --out "$p/layers.npz"
    ;;
  doppler-history)
    plains_run doppler_data 2025
    plains_run doppler_data 2026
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
  interval-history)
    plains_run interval_pairs "$a/intervals" "$a/best.pt" --terrain "$a/terrain.npy" --calibration "$a/calibration.npz" \
      --start 2020-01-01 --end 2025-01-01
    ;;
  select-interval)
    plains_run interval_pairs "$p/intervals" "${members[@]}" "${base[@]}" --start 2025-01-03 --end 2026-01-01 --selection
    plains_run train_interval "$a/intervals" "$p/fusion/interval.npz" --selection "$p/intervals"
    ;;
  select-window)
    plains_run train_echo_window "$a/replay" "$p/replay" "$p/fusion/echo_window.pt"
    ;;
  select-ranges)
    plains_run range_samples "$p/replay" "$p/ranges.npy" --selection
    plains_run train_ranges "$a/ranges.npy" "$p/ranges.npy" "$p/ranges.npz"
    ;;
  sensors)
    plains_run pack_sensors --end 2026-01-01
    plains_run fusion_data "$a/replay" "$a/images"
    plains_selection
    plains_run fusion_data "$p/replay" "$p/images" --selection
    plains_run train_sensor "$a/images" "$p/fusion" --selection "$p/images"
    plains_run train_strength "$p/images" "$p/fusion" --source "$a/images"
    ;;
  conditions)
    plains_run ground --first 2020 --last 2025
    plains_run precip_cases "$a/replay" "$a/hydro" "$a/best.pt"
    plains_run snow_cases "$a/pack" "$a/best.pt" --terrain "$a/terrain.npy" --calibration "$a/calibration.npz" \
      --mode train --start 2020-01-01 --end 2025-01-01
    ;;
  selection)
    plains_selection
    ;;
  select-precip)
    plains_selection
    plains_run precip_cases "$p/replay" "$p/hydro" "${members[@]}" --selection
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
  select-roads)
    plains_run verify_roads "${fit}roads/response.npz" "${members[@]}" "${base[@]}" \
      --select "$p/roads.npz" --start 2025-01-01 --end 2026-01-01
    ;;
  select-rural)
    plains_run verify_roads "${fit}rural/response.npz" "${members[@]}" "${base[@]}" \
      --roadside "$p/roads.npz" --select "$p/rural.npz" --start 2025-01-01 --end 2026-01-01
    ;;
  test-core)
    plains_run ground --first 2026 --last 2026
    plains_run verification "${members[@]}" --terrain "$p/terrain.npy" "${test_dates[@]}" \
      --stride 7 --all-hours --out "$p/test"
    plains_run calibration "$p/test.npz" "$p/calibration.npz" --test "$p/core.json"
    plains_run verify_joint "$p/test.npz" "${members[@]}" "${base[@]}" --response "$p/ground.npz" \
      --precip "$p/fusion/precip.pt" --residual "$p/fusion/residual.pt" --marine "$p/ocean.npz" \
      --recent "$p/immediate.npz" --ranges "$p/ranges.npz" --replay "$p/test_replay" --out "$p/joint.json"
    plains_run verify_reference "${members[@]}" "${base[@]}" "${test_dates[@]}" --out "$p/reference.json"
    ;;
  test-columns)
    plains_run train_columns "$columns" --first 2026-01-01 --end 2026-12-20 --test "$p/vertical.json"
    plains_run verify_columns "${members[@]}" "${base[@]}" "${test_dates[@]}" \
      --vertical "$columns/vertical.npz" --air "$p/air.pt" --layers "$p/layers.npz" --out "$p/columns.json"
    ;;
  test-distribution)
    plains_run daily_pairs "$p/test_daily" "${members[@]}" "${base[@]}" "${test_dates[@]}"
    plains_run train_daily "$p/test_daily" "$p/fusion" --test "$p/daily.json"
    ;;
  test-interval)
    plains_run interval_pairs "$p/test_intervals" "${members[@]}" "${base[@]}" "${test_dates[@]}"
    plains_run train_interval "$p/test_intervals" "$p/fusion/interval.npz" --test "$p/interval.json"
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
    plains_run precip_cases "$p/test_replay" "$p/test_hydro" "${members[@]}"
    plains_run train_precip "$p/test_hydro" "$p/fusion/precip.pt" --test "$p/precip.json"
    ;;
  test-snow)
    plains_run ground --first 2026 --last 2026
    plains_snow_samples test_pack "${test_dates[@]}"
    plains_run train_snow "$p/test_pack-sparse" "$p/test_pack-full" "$p/fusion/snow.pt" --test "$p/snow.json"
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
  test-roads)
    plains_run train_roads "$p/roads.npz" --test "$p/spatial.json"
    plains_run verify_roads "$p/roads.npz" "${members[@]}" "${base[@]}" "${test_dates[@]}" --test "$p/road_test.json"
    ;;
  test-rural)
    plains_run train_roads "$p/rural.npz" --test "$p/rural_spatial.json"
    plains_run verify_roads "$p/rural.npz" "${members[@]}" "${base[@]}" "${test_dates[@]}" --roadside "$p/roads.npz" --test "$p/rural_test.json"
    ;;
  test-sensors)
    plains_run pack_sensors "${test_dates[@]}"
    plains_evaluation
    plains_run fusion_data "$p/test_replay" "$p/test_images"
    plains_run train_sensor "$p/test_images" "$p/fusion" --test "$p/sensors.json"
    plains_run train_strength "$p/test_images" "$p/fusion" --test "$p/strength.json"
    plains_run verify_feedback "$p/test_replay" "$p/feedback.json" --stride 23 --recent "$p/immediate.npz"
    ;;
  package)
    name=${2:?Give the new release a unique name}
    "$py" - "$p" <<'PY'
import json
import sys
from pathlib import Path

folder = Path(sys.argv[1])
report = json.loads((folder / 'joint.json').read_text())
report['core'] = json.loads((folder / 'core.json').read_text())
for key in ('sensors', 'strength', 'daily', 'vertical', 'columns', 'reference', 'motion', 'feedback', 'precip', 'ground', 'snow', 'gusts', 'interval', 'doppler', 'phase', 'echo_window'):
    report[key] = json.loads((folder / f'{key}.json').read_text())
report['roads'] = json.loads((folder / 'road_test.json').read_text())
report['roads']['spatial'] = json.loads((folder / 'spatial.json').read_text())
report['rural'] = json.loads((folder / 'rural_test.json').read_text())
report['rural']['spatial'] = json.loads((folder / 'rural_spatial.json').read_text())
(folder / 'report.json').write_text(json.dumps(report, allow_nan=False, indent=2))
PY
    plains_run release "$name" "${members[@]}" "${base[@]}" --report "$p/report.json" \
      --sensors "$p/fusion" --vertical "$columns/vertical.npz" --daily "$p/fusion/daily.pt" --cloud "$cloud" --tracking "$tracking" \
      --gusts "$p/fusion/gusts.pt" --residual "$p/fusion/residual.pt" --interval "$p/fusion/interval.npz" --doppler "$p/doppler.npz" \
      --phase "$p/fusion/phase.npz" --ocean "$p/ocean.npz" --immediate "$p/immediate.npz" \
      --echo-window "$p/fusion/echo_window.pt" --ranges "$p/ranges.npz" \
      --air "$p/air.pt" --layers "$p/layers.npz" --roads "$p/roads.npz" --rural "$p/rural.npz" --precip "$p/fusion/precip.pt" --ground "$p/ground.npz" --snow "$p/fusion/snow.pt"
    ;;
  *)
    echo "Usage: $0 STAGE [release-name]"
    echo 'history radar abi flashes clouds roads rural anchor replay full adv third calibrate auxiliary tracking air select-air'
    echo 'daily-history interval-history select-interval test-interval select-window test-window'
    echo 'range-history select-ranges'
    echo 'select-phase test-phase buoy-history select-ocean select-immediate'
    echo 'doppler-history select-doppler test-doppler'
    echo 'conditions gust-history selection select-precip select-gusts select-residual select-ground select-snow evaluation test-precip test-gusts test-ground test-snow'
    echo 'distribution sensors select-roads select-rural test-core test-columns test-distribution test-motion test-sensors test-roads test-rural package'
    [[ ${1:-help} == help ]]
    ;;
esac
