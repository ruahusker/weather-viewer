# FART overnight verification & training campaign (25 December 2026)

**Status:** All three tracks complete · **Live production unchanged (`r12` active & healthy)** · **Observation-only boundary strictly preserved**

[Operating handoff](FART-HANDOFF.md) · [Priority 1–3 campaign report](fart-priority-campaign-20261225.md) · [Accuracy roadmap](fart-accuracy-roadmap.md)

---

## Executive summary

This unattended overnight campaign completed housekeeping, ran strict promotion-gate audits on **Track 1 (`QPFDistNet-v1`)** and **Track 2 (`StormUNet-v1 + bounded-advection-v2`)**, and executed **Track 3 (`SynopticPlainsNet-v1`, 3 members × 20,000 steps)** on Mac MPS with 2025 linear calibration and 2026 ASOS + independent rural USCRN verification.

| Track | Goal | Outcome | Live `r12` impact |
|---|---|---|---|
| **Housekeeping** | Push `6f042ea` and remove stale runtime systemd drop-ins | **Done** (`65ff222..6f042ea` pushed; `/run/systemd/system.control/weather-plains.service.d/` removed; only `preview.conf` active) | None (zero restart) |
| **Track 1 — `QPFDistNet-v1`** | 24h liquid & COOP snowfall independent 2026 gate (`verify_qpf_24h.py`) | **Gate failed** — huge heavy-rain (`1.00″` CSI 2.8×–9.5×) and heavy-snow (`3.0″`/`6.0″` hits 2×–11×) gains, but aggressive `wet_cutoff=0.20–0.35` regressed `1.0″` Kuchera COOP snow hits at all three leads | Kept `r12` untouched |
| **Track 2 — `StormUNet-v1 + Track`** | Layer `bounded-advection-v2`, freeze on 2025 dev, verify on `spatial_check` + disjoint `echo-audit-v2a/v2b` | **Gate failed** (`all_cohorts_passed=False`) — strong `spatial_check` F04–12 gains, but trailed `r12` on disjoint 2,342-case `echo_audit_v2_pooled` F04–06 20 dBZ and F07–12 35 dBZ | Kept `r12` untouched |
| **Track 3 — `SynopticPlainsNet-v1` (full)** | 3 members × 20,000 steps + 2025 linear cal + 2026 ASOS/USCRN + buoy ablation | **Complete** (offline only) — T gap vs `v2a` shrunk 71–75% from the 4.2k-step prototype; statistical ties on USCRN F01/F48; significant ASOS F12–48 buoy gains, but still trails `v2a` core overall | Offline only (not promoted) |

**Observation-only boundary:** Zero HRRR, NWP, reanalysis, or model-assisted products entered training, QC, target labels, calibration, selection, or evaluation. USCRN stations (128 sites) were strictly reserved for independent evaluation.

**Mirrored lightweight artifacts on Vibe:** `data/plains/conus/training/mac-approved/overnight-campaign-20261225/{p3b_qpf,p1_storm_unet_track,p2_synoptic_full}/`. Checkpoints remain on the Mac training host.

---

## Housekeeping

- Pushed local commit `6f042ea` (`Add FART Priority 1-3 models, tests, and 2026 verification report`) to `origin/main`.
- Removed stale runtime control drop-ins under `/run/systemd/system.control/weather-plains.service.d/` and ran `systemctl daemon-reload` without restarting `weather-plains.service`.
- Verified `DropInPaths=/etc/systemd/system/weather-plains.service.d/preview.conf`, `ActiveState=active`, `CPUWeight=40`, `MemoryHigh=15032385536` (14 GiB), `MemoryMax=16106127360` (15 GiB).

---

## Track 1 — `QPFDistNet-v1` 24-hour liquid & COOP snowfall gate

- **Script:** `pipeline/plains/verify_qpf_24h.py`
- **Frozen selection receipt:** `p3b_qpf/selection.json` SHA-256 `c7274e94bd9610710c4f7655084979b1e2c2444f4e6aeb546a74322bce70157d`
- **Verification receipt:** `p3b_qpf/verification_24h_2026.json` SHA-256 `a083a69d64dc17ab58d336a0263109546fbc5546cbf89c9dd4cd52eafc425247`
- **Cohort:** 2026 COOP reports (`cooperative-2026.npy`, `winter_replay.py` random hour-mod-6 sampling, fixed seed): **232,400** 24h liquid pairs, **184,219** explicit 24h snowfall pairs, **51 weeks**, **350 days**. Runtime: 1,138.0 s on Mac MPS.
- **Note on calibration:** `p3b_qpf/calibration.json` had `wet_cutoffs = {1-3: 0.3521, 4-12: 0.3026, 13-24: 0.3026, 25-48: 0.2532, 49-60: 0.2037}` and `scales = {1-3: 1.3316, 4-12..49-60: 1.5}` (hitting the `1.5×` cap). Live integration would keep `v2a`'s calibrated `P(wet)` (`weather[:, 10]`) untouched (`p_wet_brier_delta = 0.0`).
- **Floor bug in `qpf_dist_expected`:** Calling `reconstruct_amount(..., wet_cutoff=0.0, scale_factor=1.0)` hit `np.where(active, np.maximum(raw, 0.01), 0.0)`, applying a `0.01 in/hr` floor (`+0.24 in/day`) to every dry hour (`ME = +0.18` to `+0.19 in/day`, snow bias `7.2–12.3×`). That diagnostic variant is excluded from promotion decisions.

### 24-hour liquid totals (`v2a_live` vs frozen `qpf_dist_clipped`)

| Lead | `v2a_live` MAE | `qpf_dist_clipped` MAE | 95% CI (`new − v2a`) | `0.01″` CSI (bias) | `0.50″` CSI (bias) | `1.00″` CSI (bias) | `1.00″` CSI CI95 |
|---|---:|---:|---|---|---|---|---|
| **F24** | `0.08213` | `0.08003` (−2.6%) | `[-0.00449, +0.00067]` | `0.4276 (2.13)` → `0.4021 (0.59)` | `0.2334 (0.51)` → **`0.2685 (0.74)`** | `0.0505 (0.11)` → **`0.1391 (0.56)`** (2.8×) | `[+0.0671, +0.1092]` |
| **F42** | `0.09748` | **`0.09054`** (−7.1%) | `[-0.01085, -0.00271]` | `0.3443 (2.69)` → `0.3049 (0.55)` | `0.1144 (0.31)` → **`0.1666 (0.60)`** | `0.0112 (0.04)` → **`0.0746 (0.40)`** (6.7×) | `[+0.0403, +0.0868]` |
| **F60** | `0.11162` | **`0.09872`** (−11.6%) | `[-0.01865, -0.00688]` | `0.2862 (3.32)` → `0.2373 (0.58)` | `0.0533 (0.15)` → **`0.1128 (0.51)`** | `0.0040 (0.01)` → **`0.0381 (0.27)`** (9.5×) | `[+0.0172, +0.0531]` |

*(On `v2a_prior` before `PrecipNet`: MAE `0.08216 / 0.09770 / 0.11214`, `1.00″` CSI `0.0500 / 0.0140 / 0.0044`.)*

### 24-hour COOP snowfall (`v2a_live` vs frozen `qpf_dist_clipped`)

| Lead | Method | MAE (in) | ME (in) | `0.1″` hits / 5,356 | `1.0″` hits / 3,107 (CSI) | `3.0″` hits / 1,113 (CSI) | `6.0″` hits / 296 |
|---|---|---:|---:|---:|---:|---:|---:|
| **F24** | `v2a` Kuchera | `0.05384` | `−0.02004` | `4,250` | `852 (0.2400)` | `110 (0.0942)` | `21` |
| **F24** | `qpf` Kuchera | `0.05218` | `−0.02893` | `1,940` | **`814 (0.2239)`** *(−38)* | **`161 (0.1274)`** | **`32`** |
| **F24** | `v2a` → `qpf` 10:1 | `0.06225 → 0.06236` | `−0.0158 → −0.0210` | `4,338 → 2,019` | `656 → 713 (0.1778)` | `76 → 143 (0.0994)` | `12 → 20` |
| **F42** | `v2a` Kuchera | `0.06573` | `−0.01423` | `4,187` | `581 (0.1521)` | `80 (0.0683)` | `7` |
| **F42** | `qpf` Kuchera | `0.06211` | `−0.02602` | `1,221` | **`526 (0.1313)`** *(−55)* | **`156 (0.1250)`** | **`34`** |
| **F42** | `v2a` → `qpf` 10:1 | `0.07485 → 0.07062` | `−0.0089 → −0.0200` | `4,132 → 1,303` | `459 → 530 (0.1215)` | `29 → 111 (0.0787)` | `0 → 9` |
| **F60** | `v2a` Kuchera | `0.07523` | `−0.00888` | `4,221` | `387 (0.1011)` | `21 (0.0182)` | `1` |
| **F60** | `qpf` Kuchera | `0.07028` | `−0.02496` | `895` | **`355 (0.0845)`** *(−32)* | **`75 (0.0504)`** | **`11`** |
| **F60** | `v2a` → `qpf` 10:1 | `0.08651 → 0.07999` | `−0.0007 → −0.0164` | `4,325 → 924` | `295 → 348 (0.0727)` | `3 → 43 (0.0266)` | `0 → 4` |

**Gate verdict — FAILED (do not promote):** Heavy-rain (`0.50″`, `1.00″`) and heavy-snow (`3.0″`, `6.0″`) CSI gains are large and statistically significant (e.g. F42 Kuchera `3.0″` CSI CI `[+0.0040, +0.0983]`), but the aggressive `wet_cutoff` wiped out light/marginal snow events (`0.1″` hits dropped 54–79% and **`1.0″` Kuchera hits regressed at all three leads**: −38 / −55 / −32). **Fix for next round:** remove the `0.01 in/hr` floor in `reconstruct_amount()` and calibrate a much softer light-snow-preserving cutoff (or directly train on Track 3 / `v3` core features if adopted).

---

## Track 2 — `StormUNet-v1 + bounded-advection-v2` multi-cohort 2026 audit

- **Scripts:** `pipeline/plains/storm_unet_track.py` (tuning/freeze/audit), `pipeline/plains/storm_unet_live.py` (CONUS tiled CPU inference; fixed `RadarHistory` attributes and `nexrad_locations.json` `[lon, lat]` ordering; 5/5 unit tests passing in `tests/test_plains_storm_unet_live.py`).
- **2025 development selection (`spatial-v1/development`, 1,213 matched cases, 52 weeks):**
  - Pure untracked `StormUNet-v1` scored `obj=+0.4778` (F01–03 20/35 dBZ CSI `0.299/0.240` vs `r12` `0.296/0.228`) — **beating every `Tracked` curve**, because pixelwise advection blending partially disrupts the 2D CNN's already-advected spatial input.
  - Because `best_pure` missed the strict early FSS dev gate (`early_ok=False`), `freeze()` selected `decay-1-growth-1.0` with **`hybrid_early=True`** (`r12` on F01–03, `StormUNet+Track` on F04–12; `obj=+0.5104`).
  - Frozen receipt: `p1_storm_unet_track/selection.json` SHA-256 `7a2275ba04149c6d7b54a49ae4a6a48df882beb1a484164e291bca6a49a64846`.
- **Vibe CPU benchmark (`data/plains/env/bin/python`, 2-member ensemble, `TILE=128`, `stride=104`, 24 px Hann overlap):**
  - `1-thread bs=1`: `141.3 ms/tile`; `1-thread bs=4`: `129.9 ms/tile`; `3-thread bs=1`: `65.9 ms/tile`; **`3-thread bs=4`: `61.3 ms/tile`** (~`74 s` for 100 tiles × 12 leads, or ~`55 s` on F04–12 only under `hybrid_early=True`; peak RSS `391 MB` during synthetic micro-benchmark).

### Independent 2026 audit across 4,084 cases (50 weeks each)

| Cohort | Lead | Thr | New CSI | `r12` CSI | 95% CI (`new − r12`) | New FSS33 | `r12` FSS33 | Bias (new / `r12`) |
|---|---|---:|---:|---:|---|---:|---:|---|
| `spatial_check` (1,742) | F4–6 | 20 dBZ | `0.2029` | `0.1992` | `[-0.0233, +0.0311]` | `0.4803` | `0.4825` | `0.83 / 0.80` |
| `spatial_check` | F4–6 | 35 dBZ | **`0.1124`** | `0.0724` | `[-0.0108, +0.0918]` | **`0.3475`** | `0.3073` | `0.80 / 0.34` |
| `spatial_check` | F7–12 | 20 dBZ | **`0.1575`** | `0.0932` | **`[+0.0166, +0.1114]`** | **`0.3653`** | `0.2596` | `0.90 / 0.29` |
| `spatial_check` | F7–12 | 35 dBZ | **`0.0578`** | `0.0443` | `[-0.0176, +0.0497]` | **`0.1662`** | `0.1361` | `0.91 / 0.60` |
| `spatial_check` | F1–12 | 20 dBZ | `0.2153` | `0.1988` | `[-0.0059, +0.0406]` | `0.4896` | `0.4828` | `1.03 / 0.75` |
| `echo_audit_v2a` (1,185) | F4–6 | 35 dBZ | `0.0727` | `0.0895` | `[-0.0565, +0.0245]` | `0.2425` | `0.3247` | `0.50 / 0.29` |
| `echo_audit_v2a` | F7–12 | 35 dBZ | `0.0178` | `0.0484` | `[-0.0828, +0.0159]` | `0.0526` | `0.1357` | `0.88 / 0.87` |
| `echo_audit_v2b` (1,157) | F4–6 | 20 dBZ | `0.2019` | `0.2527` | **`[-0.0884, -0.0139]`** | `0.4937` | `0.5883` | `0.73 / 0.84` |
| `echo_audit_v2b` | F4–6 | 35 dBZ | **`0.1060`** | `0.0326` | **`[+0.0001, +0.1308]`** | **`0.3581`** | `0.1696` | `0.62 / 0.24` |
| **`echo_audit_v2_pooled` (2,342)** | F4–6 | 20 dBZ | `0.1969` | **`0.2212`** | `[-0.0502, +0.0036]` | `0.4813` | **`0.5327`** | `0.72 / 0.81` |
| **`echo_audit_v2_pooled`** | F4–6 | 35 dBZ | **`0.0908`** | `0.0591` | `[-0.0148, +0.0831]` | **`0.3047`** | `0.2555` | `0.56 / 0.26` |
| **`echo_audit_v2_pooled`** | F7–12 | 20 dBZ | **`0.1511`** | `0.1102` | `[-0.0027, +0.0922]` | **`0.3472`** | `0.2984` | `0.97 / 0.33` |
| **`echo_audit_v2_pooled`** | F7–12 | 35 dBZ | `0.0429` | **`0.0584`** | `[-0.0613, +0.0424]` | `0.1282` | **`0.1713`** | `0.72 / 0.67` |
| **`echo_audit_v2_pooled`** | **F1–12** | **20 dBZ** | `0.2222` | `0.2255` | `[-0.0225, +0.0209]` | `0.4988` | `0.5310` | `1.01 / 0.76` |
| **`echo_audit_v2_pooled`** | **F1–12** | **35 dBZ** | `0.1007` | `0.1013` | `[-0.0245, +0.0261]` | `0.3061` | `0.3198` | `0.77 / 0.66` |

*(F01–03 matched `r12` identically across all cohorts via `hybrid_early=True`.)*

**Gate verdict — FAILED (`all_cohorts_passed=False`, do not promote):** Adding the disjoint 2,342-case `echo-audit-v2` cohorts caught a real generalization gap: while `StormUNet-v1` beats `r12` where `r12` collapses (F04–06 35 dBZ bias `0.26` and F07–12 20 dBZ bias `0.33`), the 5-site / 4.2k-step U-Net trailed `r12` on `echo_audit_v2_pooled` F04–06 20 dBZ (with `v2b` CI strictly negative), F07–12 35 dBZ, and overall F01–12 FSS33. The `p1_storm_unet/tiles/` cache on Mac was removed after auditing (113 GiB free).

---

## Track 3 — Full 3-member `SynopticPlainsNet-v1` (20,000 steps/member, offline only)

- **Script:** `pipeline/plains/train_synoptic.py` (`--members 3 --steps 20000 --out p2_synoptic_full`)
- **Selection receipt:** `p2_synoptic_full/selection.json` SHA-256 `201dba9c40fa15afe176c694680a63b7c17792978e84704b13fcb811a4ae746e`
- **Training:** 2017–2024 (NDBC buoys 2020–2024), 2025 dev + 240-start linear calibration (`calibration_2025.json`), 1,750,595 params/member, ~85 min/member on Mac MPS (~4.3 h total including verification):
  - `m1` (`seed=41234, drop=0.08, sdrop=0.15`): `best_val=4.1887@13750` (down from `4.3013` in the 4.2k-step prototype)
  - `m2` (`seed=52345, drop=0.11, sdrop=0.20`): `best_val=4.2200@17500` (down from `4.3396`)
  - `m3` (`seed=63456, drop=0.06, sdrop=0.10`): **`best_val=4.1584@13750`** (best member; lower regularization helped)

### 2026 ASOS verification (1,080 stations, 288 starts — uncalibrated raw vs `v2a` core)

| Lead | T MAE: syn / no-buoy / `v2a` (°F) | Buoy T CI95 (`ON − OFF`) | Td MAE: syn / `v2a` (°F) | Wind MAE: syn / `v2a` (mph) | P MAE: syn / no-buoy / `v2a` (hPa) | POP Brier: syn / `v2a` |
|---:|---|---|---|---|---|---|
| **F01** | `1.183 / 1.182 / 1.141` | `[0.0000, +0.0015]` | `1.145 / 1.116` | `2.188 / 2.134` | `0.330 / 0.330 / 0.316` | `0.02034 / 0.01981` |
| **F06** | `2.364 / 2.366 / 2.263` | `[-0.0050, +0.0012]` | `2.449 / 2.329` | `2.823 / 2.758` | `0.835 / 0.836 / 0.804` | `0.03145 / 0.03091` |
| **F12** | `2.792 / 2.798 / 2.681` | **`[-0.0111, -0.0014]`** | `2.963 / 2.830` | `3.013 / 2.953` | `1.250 / 1.254 / 1.170` | `0.03420 / 0.03355` |
| **F24** | `3.178 / 3.192 / 3.058` | **`[-0.0236, -0.0048]`** | `3.408 / 3.273` | `3.189 / 3.121` | `2.124 / 2.131 / 1.972` | `0.03704 / 0.03637` |
| **F36** | `3.753 / 3.776 / 3.645` | **`[-0.0447, -0.0008]`** | `4.072 / 3.922` | `3.461 / 3.407` | `3.026 / 3.038 / 2.851` | `0.03865 / 0.03842` |
| **F48** | `4.270 / 4.315 / 4.194` | **`[-0.0829, -0.0095]`** | `4.679 / 4.540` | `3.616 / 3.565` | `3.781 / 3.789 / 3.629` | `0.04046 / 0.03979` |
| **F60** | `4.987 / 5.014 / 4.867` | `[-0.0854, +0.0309]` | `5.402 / 5.220` | `3.746 / 3.712` | `4.304 / 4.309 / 4.191` | `0.04234 / 0.04196` |

- Compared to the 4.2k-step prototype, the ASOS raw T gap vs `v2a` shrunk **71%** at F24 (`+0.418 → +0.120°F`) and **75%** at F48 (`+0.306 → +0.076°F`).
- NDBC buoys are **strictly statistically beneficial** on ASOS temperature across **F12–F48** (up to `−0.045°F` at F48).

### 2026 independent rural USCRN verification (128 stations, 288 starts)

| Lead | T raw (°F) | T 2025-cal (°F) | T no-buoy (°F) | `v2a` core (°F) | CI95 (`cal − v2a`) | Buoy CI95 (`ON − OFF`) | POP Brier: raw / `v2a` |
|---:|---:|---:|---:|---:|---|---|---|
| **F01** | `2.524` | **`2.496`** | `2.521` | `2.493` | `[-0.0031, +0.0098]` *(tie)* | `[+0.0028, +0.0045]` | `0.02440 / 0.02407` |
| **F06** | `3.101` | `3.050` | `3.088` | `3.011` | `[+0.0249, +0.0535]` | `[+0.0090, +0.0172]` | `0.03213 / 0.03165` |
| **F12** | `3.398` | `3.338` | `3.376` | `3.303` | `[+0.0169, +0.0524]` | `[+0.0149, +0.0272]` | `0.03331 / 0.03291` |
| **F24** | `3.674` | `3.640` | `3.650` | `3.610` | `[+0.0046, +0.0562]` | `[+0.0144, +0.0329]` | `0.03717 / 0.03636` |
| **F36** | `4.142` | `4.124` | `4.126` | `4.061` | `[+0.0143, +0.1131]` | `[-0.0084, +0.0416]` | `0.03705 / 0.03686` |
| **F48** | `4.604` | **`4.589`** | `4.611` | `4.554` | `[-0.0237, +0.0957]` *(tie)* | `[-0.0416, +0.0251]` | `0.04093 / 0.04007` |
| **F60** | `5.167` | `5.172` | `5.147` | `5.054` | `[+0.0283, +0.2107]` | `[-0.0344, +0.0782]` | `0.04069 / 0.04034` |

**Interpretation & recommended next move:** `SynopticPlainsNet-v1` closed most of the gap to `v2a` and proved statistically significant ASOS buoy skill across F12–48 (plus statistical ties with `v2a` on rural USCRN at F01 and F48), **but** replacing `v2a` wholesale from scratch with a smaller backbone still loses `+0.076` to `+0.138°F` on ASOS and `+0.004` to `+0.024°F` from buoy perturbation at F01–24 on rural USCRN. The highest-leverage next steps are:
1. **Graft NDBC buoy cross-attention directly onto `v2a`** (fine-tuning as `v3`, adding GOES-West/North American border stations) instead of training a smaller backbone from scratch.
2. **Fix Track 1 (`QPFDistNet`)** by removing the `0.01 in/hr` floor in `reconstruct_amount()` and softening the light-precip cutoff so it preserves `0.1″`/`1.0″` snow hits while keeping the 2.8×–9.5× heavy-rain gains (ideally right after choosing `v2a` vs `v3`).
3. **Scale Track 2 (`StormUNet-v2`)** beyond 5 training radar sites and 4.2k steps with longer/multi-site training and evaluate pure (untracked) U-Net vs hybrid F01–03 `r12`.

---

## Automated regression verification (Vibe)

All suites passed with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`:

- `data/plains/env/bin/python -m unittest tests.test_fart -q`: **15 OK**
- `data/plains/env/bin/python -m unittest discover -s tests -p 'test_plains*.py' -q`: **281 OK** (2 skipped)
- `WX_PLAINS_DOMAIN=conus data/plains/env/bin/python -m unittest tests.test_plains_echo_domain tests.test_plains_storm_unet tests.test_plains_storm_unet_live tests.test_plains_synoptic tests.test_plains_spatial_qpf -q`: **39 OK**
- `.venv/bin/python -m unittest tests.test_performance tests.test_regressions tests.test_model_webp -q`: **96 OK**
- `node tests/frontend.test.cjs`: **88 OK** (0 failed)
