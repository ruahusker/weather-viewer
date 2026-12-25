# FART Priority 1–3 research campaign (25 December 2026)

[Operating handoff](FART-HANDOFF.md) · [Accuracy roadmap](fart-accuracy-roadmap.md) · [Continental reflectivity report](fart-continental-reflectivity.md)

**Summary.** Four isolated, observation-only candidate experiments covering all three priorities were implemented, trained on the Mac M1 Pro GPU (`WX_PLAINS_TRAIN_DEVICE=mps`, `PYTORCH_ENABLE_MPS_FALLBACK=0`), frozen with SHA-256 selection receipts before opening 2026 data, and independently evaluated against the live `r12` release (`fart-conus-v2a` + `fart-echo-12-track-v1`). **Live production (`r12`) was not modified.**

| Priority | Experiment | Frozen `selection.json` SHA-256 | Verdict |
|---|---|---|---|
| **1** | `StormUNet-v1` (2D residual U-Net, radar + GOES + FART env) | `7aae880fa5351fb9aa5c93510fa7cd2bccd4ca41c9935ca7e2ab4873fac10a6a` | **Strong F04–12 win; integrate with tracking before promotion** |
| **2** | `SynopticPlainsNet-v1` (NDBC buoys + 6h Evolution + `hub_dim=144` + spatial dropout) | `5d17d2973ff4b9ac67dbd119121184e25334ee2059e96c176c6c34cf3b5d351a` | **Buoy signal validated (F12–48); needs full ~20k-step run** |
| **3A** | `SpatialDownscaler-v1` (3DEP terrain MLP trained leave-station-out on ASOS) | Stored in `p3a_downscale/selection.json` | **Rejected (overfits airport microclimates vs remote USCRN)** |
| **3B** | `QPFDistNet-v1` (ordinal/quantile QPF distribution specialist) | `c7274e94bd9610710c4f7655084979b1e2c2444f4e6aeb546a74322bce70157d` | **Clear deterministic QPF win; keep calibrated `P(wet)` separately** |

All source modules live in `pipeline/plains/` and tests in `tests/`. Reports, `selection.json` receipts, `scores.jsonl`, and calibration metadata are mirrored on Vibe at `data/plains/conus/training/mac-approved/priority-campaign-20261225/`. Training checkpoints remain on the Mac under `data/plains/conus/training/priority_20261225/`. No HRRR, NWP, reanalysis, or USCRN data entered any training, calibration, or selection step.

---

## Priority 1 — `StormUNet-v1` (2D Spatiotemporal Reflectivity, F01–F12)

- **Code:** `pipeline/plains/storm_unet.py`, `pipeline/plains/train_storm_unet.py`, `tests/test_plains_storm_unet.py`.
- **Architecture:** Compact 4-stage residual 2D U-Net (`GroupNorm` + `SiLU` + FiLM conditioning on 38 non-coordinate FART atmosphere channels + 7 deterministic time features), operating on 128 × 128 native 3 km radar-centered tiles (31 spatial channels: base sweeps at `t-20m`/`t0` + tendency, initial composite/1 km + vertical depths, optical-flow advected sweeps, flow vectors, local 9/33 km storm fractions, GOES-19 ABI C13/C09 BT & 20-min cooling + mask, radial range + validity; plus 12 broadcast mesoscale env channels). No site IDs or lat/lon shortcuts.
- **Training:** 2 members (`base_width=32`, 1.14M params, `best_dev_loss=1.1095@1800` in 15.2 min; `base_width=40`, `best_dev_loss=1.1078@1650` in 20.3 min) over 7,301 tiles (`2020-04-04` to `2024-12-28`, `has_abi=7,255`). Selection & per-lead monotonic cutoffs fit strictly on 1,234 2025 development tiles.
- **CPU inference latency:** **123.0 ms per 128 × 128 tile** for the 2-member ensemble on Mac CPU.
- **Independent 2026 paired evaluation:** **1,742 matched cases** across `spatial-v1/check/site-1..6` (**50 calendar weeks**), scored on identical masked cells (15.1–143.9 km) against the frozen `r12` `fart-echo-12-track-v1` release and advection-only baseline.

### Composite reflectivity (`reflectivity`)

| Lead | Cases | Thr | `r12` CSI | `StormUNet` CSI | `r12` 33 km FSS | `StormUNet` 33 km FSS | `r12` bias | `StormUNet` bias | 95% weekly CI (`ΔCSI`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| F01–03 | 449 | 20 dBZ | 0.3160 | 0.3120 | 0.6838 | 0.6228 | 1.50 | 1.41 | `[-0.0245, +0.0165]` |
| F01–03 | 449 | 35 dBZ | **0.2332** | 0.1921 | **0.6638** | 0.5045 | 1.21 | 1.29 | `[-0.0789, -0.0010]` |
| F04–06 | 431 | 20 dBZ | 0.1992 | **0.2062** | 0.4825 | 0.4597 | 0.80 | 0.88 | `[-0.0216, +0.0369]` |
| F04–06 | 431 | 35 dBZ | 0.0724 | **0.1094** | 0.3073 | **0.3122** | 0.34 | **0.96** | `[-0.0061, +0.0864]` |
| F07–12 | 862 | 20 dBZ | 0.0932 | **0.1593** | 0.2596 | **0.3630** | 0.29 | **0.94** | **`[+0.0167, +0.1139]`** |
| F07–12 | 862 | 35 dBZ | 0.0443 | **0.0572** | 0.1361 | **0.1588** | 0.60 | **0.97** | `[-0.0194, +0.0497]` |
| F01–12 | 1,742 | 20 dBZ | 0.1988 | **0.2144** | 0.4828 | 0.4661 | 0.75 | **1.05** | `[-0.0082, +0.0405]` |
| F01–12 | 1,742 | 35 dBZ | 0.1118 | 0.1093 | 0.3484 | 0.2988 | 0.70 | **1.06** | `[-0.0242, +0.0225]` |

### Interpretation and tradeoffs
- **Why F04–12 improved sharply:** Seeing the full 2D radar + GOES cloud-top cooling field prevents storms from collapsing after hour 3 (`r12` coverage bias dropped to `0.29–0.34`, while `StormUNet` held `0.94–0.97`). Composite 20 dBZ CSI at F07–12 jumped **+70.9%** with the entire 95% weekly CI strictly above zero; F04–06 35 dBZ CSI jumped **+51.1%**, and F07–12 35 dBZ Brier improved from `0.00691` to `0.00666`.
- **Where `r12` still wins:** At **F01–03** (and overall `refl_1km`/`base_echo` FSS), `r12`'s `bounded-advection-v2` explicit cell-tracking outperformed raw un-tracked `StormUNet` (`0.2332` vs `0.1921` 35 dBZ CSI at F01–03). Also `StormUNet` composite MAE was slightly higher over F07–12 (`3.408` vs `2.947 dBZ`) because restoring active storm area incurs displacement penalties when storms shift off-grid.
- **Next integration step:** Apply `bounded-advection-v2` tracking on top of `StormUNet` (or blend `r12` at F01–03 with `StormUNet` at F04–12), validate on a fresh held-out check set, and verify continental tiling before promoting.

---

## Priority 2 — `SynopticPlainsNet-v1` (NDBC Buoys + 6h Evolution + Spatial Dropout)

- **Code:** `pipeline/plains/synoptic_net.py`, `pipeline/plains/train_synoptic.py`, `tests/test_plains_synoptic.py`.
- **Architecture:** 1,750,595 parameters (`hub_dim=144`, `depth=4`, 8-head `WideTransport`). Adds a dedicated `BuoyCrossAttention` encoder over 20 North Pacific, Alaska, and Gulf NDBC buoys (lags `0, 6, 12, 24h`, strict right-closed `t-1h` availability cutoff), upgrades dynamical `Evolution` from 5 twelve-hour steps to **10 six-hour steps**, and applies **15–20% station spatial dropout** during training.
- **Training:** 2 members trained **from scratch** on 2017–2024 (`buoys` active 2020–2024, NaN pre-2020) for 4,200 steps each (`batch=8`, ~20 min/member on MPS; `m1 best_val=4.3013@4200`, `m2 best_val=4.3396@3850`). By contrast, live `fart-conus-v2a` uses regional pretraining plus 20,400–56,000 steps × 3 ensemble members.
- **Independent 2026 evaluation:** Exact same **288 starts** (`2026-01-03` to `2026-12-15`, stride 29, 50 weeks, 1,080 stations) as `fart-conus-v2a` (`core_loss.npz`), uncalibrated raw ensembles, **plus controlled buoy ablation** (`buoys ON` vs `buoys OFF` on identical weights and starts).

| Lead | `T` `v2a` (°F) | `T` `Synoptic` (°F) | `T` buoy effect (`ON−OFF`) | 95% CI (buoy `T`) | `P` buoy effect (`ON−OFF`, hPa) | 95% CI (buoy `P`) |
|---|---:|---:|---:|---|---:|---|
| F01 | 1.141 | 1.265 | −0.0012 | `[-0.0022, -0.0002]` | +0.0006 | `[-0.0006, +0.0019]` |
| F06 | 2.263 | 2.595 | −0.0027 | `[-0.0057, +0.0001]` | −0.0021 | `[-0.0052, +0.0015]` |
| F12 | 2.681 | 3.068 | **−0.0083** | **`[-0.0139, -0.0023]`** | **−0.0167** | **`[-0.0247, -0.0084]`** |
| F24 | 3.058 | 3.476 | **−0.0172** | **`[-0.0293, -0.0056]`** | **−0.0421** | **`[-0.0658, -0.0211]`** |
| F36 | 3.645 | 4.032 | **−0.0307** | **`[-0.0493, -0.0112]`** | **−0.0516** | **`[-0.0745, -0.0301]`** |
| F48 | 4.194 | 4.500 | **−0.0377** | **`[-0.0723, -0.0030]`** | **−0.0428** | **`[-0.0701, -0.0154]`** |
| F60 | 4.867 | 5.123 | −0.0321 | `[-0.0866, +0.0204]` | −0.0333 | `[-0.0703, +0.0020]` |

### Interpretation and verdict
- **Buoy signal is real and physically coherent:** Zero-leakage NDBC buoys significantly lowered **both temperature and pressure error across F12–F48**, peaking at **`−0.0516 hPa` (F36)** and **`−0.0377 °F` (F48)**.
- **Prototype is under-trained vs `v2a`:** With only 4,200 steps from scratch (`m1` still improving at step 4,200), raw MAE remained `+0.12°F` to `+0.42°F` behind `v2a` — though the gap narrowed steadily at long leads (`+0.418°F` at F24 → `+0.306°F` at F48 → `+0.256°F` at F60).
- **Verdict:** Do **not** promote this 4,200-step checkpoint. Run a full ~20k-step campaign (3 members, warm-started or cosine-converged) adding GOES-West IR/WV and Canadian/Mexican/Alaska surface + upper-air stations on top of the validated `BuoyCrossAttention` + 6h `Evolution` architecture.

---

## Priority 3A — `SpatialDownscaler-v1` (3DEP Terrain Downscaler → Independent USCRN)

- **Code:** `pipeline/plains/spatial_downscale.py`, `pipeline/plains/train_spatial_downscale.py`, `tests/test_plains_spatial_qpf.py`.
- **Architecture:** Bounded residual MLP (`±8 °F`, preserving `Td <= T`) using static USGS 3DEP descriptors (elevation, `dz`, 6 km and 24 km TPI, 9 km and 24 km roughness, slope/aspect), local neighbor empirical lapse rate, neighbor T/Td spread, solar geometry, and lead time.
- **Training:** Leave-one-station-out on 2025 ASOS replay (864 train stations, **4.14M rows**; 216 held-out spatial-dev stations, **1.02M rows**; targets strictly `< 2026-01-01`). **Zero USCRN data used in training or selection.**
- **2025 spatial-dev ASOS result:** Beat the linear `terrain.npy` baseline substantially (`T`: `3.4523 → 3.3505 °F`, **−0.102 °F**; `Td`: `3.3419 → 3.2936 °F`, **−0.048 °F**; `best_step=2000`).
- **Independent 2026 NOAA USCRN verification (130 stations, 288 starts, 50 weeks):**

| Lead | Pairs | `v2a` linear MAE (°F) | `SpatialDownscaler` MAE (°F) | `ΔMAE` (°F) | 95% weekly CI |
|---|---:|---:|---:|---:|---|
| F01 | 36,839 | **2.4801** | 2.5314 | +0.0514 | `[+0.0339, +0.0700]` |
| F06 | 36,863 | **2.9913** | 3.0507 | +0.0594 | `[+0.0446, +0.0747]` |
| F12 | 36,827 | **3.2890** | 3.3472 | +0.0582 | `[+0.0434, +0.0725]` |
| F24 | 36,795 | **3.5937** | 3.6427 | +0.0490 | `[+0.0310, +0.0667]` |
| F48 | 36,797 | **4.5276** | 4.6018 | +0.0742 | `[+0.0510, +0.0974]` |
| F60 | 36,810 | **5.0342** | 5.1162 | +0.0820 | `[+0.0552, +0.1106]` |

| Distance to nearest ASOS | USCRN sites | Pairs | `v2a` linear (°F) | `SpatialDownscaler` (°F) | `ΔMAE` (°F) |
|---|---:|---:|---:|---:|---:|
| `< 25 km` | 50 | 85,327 | **3.4276** | 3.4777 | +0.0501 |
| `25–50 km` | 52 | 87,786 | 3.4162 | **3.3952** | **−0.0211** |
| `≥ 50 km` | 28 | 47,818 | **4.4864** | 4.7238 | **+0.2374** |

### Verdict: **Rejected (do not promote)**
Independent USCRN testing caught a classic **airport-to-rural distribution shift**: training strictly on leave-station-out ASOS sites improved held-out ASOS (`−0.102 °F`) and moderate-distance USCRN (`25–50 km`, `−0.021 °F`), but badly degraded remote rural/mountain USCRN sites (`≥ 50 km`, `+0.237 °F`). Future terrain downscaling must train on **non-airport observation networks** (e.g., quality-checked RAWS/mesonet/CWOP sites with exposure QC, keeping USCRN reserved for evaluation) before considering deployment.

---

## Priority 3B — `QPFDistNet-v1` (Ordinal/Quantile Hourly QPF Distribution)

- **Code:** `pipeline/plains/qpf_dist.py`, `pipeline/plains/train_qpf_dist.py`, `tests/test_plains_spatial_qpf.py`.
- **Architecture:** 2-member residual MLP ensemble (`width=192`, `best_dev=0.4679@3195`; `width=256`, `best_dev=0.4692@2556`) on FART's exact 87-feature + 5-prior observation-only `hydro/cases.npy` schema. Outputs monotonic exceedance probabilities across `[0.01, 0.03, 0.06, 0.10, 0.20, 0.35, 0.50, 0.75]` in/hr plus a conditional heavy-tail rate head. Deterministic reconstruction zeroes output below the dev-calibrated `wet_cutoff` to eliminate `P(wet) × E[amount | wet]` drizzle smearing.
- **Chronology:** Trained/calibrated on disjoint 21-day seasonal blocks of 2025 `hydro/cases.npy` with ±72h guard bands (`train=5,836,320`, `dev=1,406,160`, `guard=438,480`). Verified on **all 7,439,040 rows** of held-out 2026 `test_hydro/cases.npy` (**4,343,154 valid gauge pairs**).
- **Bug caught & fixed during run:** Initial launch had `.sum(dim=0).mean()` instead of weighted mean `(bce.mean(dim=0) * tw).sum() / tw.sum()` in `qpf_dist_loss`; caught at step 1 (`train=665`), fixed immediately, and restarted cleanly (`train=0.695 → dev=0.468`).

### Independent 2026 verification (4,343,154 valid gauge pairs)

| Lead | Pairs | Hourly MAE (`prior → new`, in) | 95% weekly CI (`ΔMAE`) | `≥0.01"` CSI (`prior → new`) | `≥0.01"` FAR | `≥0.01"` bias | `≥0.10"` CSI (`prior → new`) | `≥0.20"` CSI (`prior → new`) |
|---|---:|---|---|---|---:|---:|---|---|
| F01–03 | 931,332 | `0.00413 →` **`0.00394`** | `[-0.00028, -0.00010]` | `0.391 →` **`0.440`** | `0.54 →` **`0.44`** | `1.56 →` **`1.22`** | `0.216 →` **`0.235`** | `0.080 →` **`0.137`** |
| F04–12 | 929,505 | `0.00506 →` **`0.00463`** | `[-0.00064, -0.00019]` | `0.254 →` **`0.294`** | `0.70 →` **`0.60`** | `2.09 →` **`1.33`** | `0.026 →` **`0.096`** | `0.0003 →` **`0.022`** |
| F13–24 | 620,819 | `0.00548 →` **`0.00458`** | `[-0.00119, -0.00058]` | `0.203 →` **`0.225`** | `0.76 →` **`0.66`** | `2.28 →` **`1.18`** | `0.002 →` **`0.051`** | `0.000 →` **`0.006`** |
| F25–48 | 1,241,176 | `0.00604 →` **`0.00472`** | `[-0.00166, -0.00096]` | `0.146 →` **`0.153`** | `0.82 →` **`0.76`** | `2.30 →` **`1.25`** | `0.000 →` **`0.020`** | `0.000 → 0.000` |
| F49–60 | 620,322 | `0.00628 →` **`0.00479`** | `[-0.00187, -0.00111]` | `0.104 →` **`0.106`** | `0.86 →` **`0.84`** | `2.04 →` **`1.51`** | `0.000 →` **`0.005`** | `0.000 → 0.000` |

### Tradeoff and recommendation
- **Unanimous win on deterministic QPF:** Strictly lower hourly MAE at **every lead group** (up to **−23.7%** at F49–60), **−2 to −10 points** lower wet-hour FAR, wet-area bias pulled from `1.56–2.30` down to `1.18–1.51`, and massive recovery of moderate/heavy hourly rates (`≥0.10"` CSI **3.8×** at F04–12 and **25.5×** at F13–24; `≥0.20"` CSI **+70%** at F01–03 and **71×** at F04–12).
- **Calibration tradeoff on `P(wet)`:** Raw `P(wet)` Brier score rose slightly (`+0.0011` to `+0.0023`, e.g., `0.02369 → 0.02484` at F01–03) due to heavy-rain class weighting. **Production integration:** keep the calibrated `prior` `P(wet)` for probabilistic displays (or Platt-recalibrate `p_exc[:, 0]` on dev data), while replacing deterministic hourly QPF (and downstream 6h/12h/24h totals) with `QPFDistNet` after a 24h accumulation and snowfall replay check.

---

## Reproducibility notes

All four training/evaluation pipelines run with:

```bash
export WX_PLAINS_DOMAIN=conus WX_PLAINS_TRAIN_DEVICE=mps PYTORCH_ENABLE_MPS_FALLBACK=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# Priority 1 (also requires WX_PLAINS_EXTENDED=1):
.venv/bin/python -um pipeline.plains.train_storm_unet {cache,train,freeze,verify}
# Priority 2:
.venv/bin/python -um pipeline.plains.train_synoptic {train,freeze,verify}
# Priority 3A (needs cached 2026 USCRN files in data/plains/conus/crn_archive/):
.venv/bin/python -um pipeline.plains.train_spatial_downscale {train,verify}
# Priority 3B:
.venv/bin/python -um pipeline.plains.train_qpf_dist {train,freeze,verify}
```

Unit tests run on Vibe without Mac access:

```bash
WX_PLAINS_DOMAIN=conus data/plains/env/bin/python -m unittest \
  tests.test_plains_storm_unet tests.test_plains_synoptic tests.test_plains_spatial_qpf -q
```
