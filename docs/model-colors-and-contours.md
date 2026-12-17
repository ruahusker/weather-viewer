# WX Viewer model colors and contours

Reviewed December 15, 2026. The combined catalog has 460 model and product combinations across 13 configurations. Its 126 distinct products match the desktop catalog. Seven additional geopotential height fields supply lines. This review covers model output, including simulated radar. Observed radar and satellite imagery have separate renderers.

The references below include NWS training conventions, examples of forecast graphics, and quantitative thresholds. I found no single NWS palette specification covering this entire catalog. The precise RGB values, contrast on a dark map, and choices about label density are viewer design decisions. A model forecast is distinct from an official warning, outlook or aviation observation.

## Pressure, upper air and wind

The [NWS Warning Decision Training Division hand analysis guide](https://training.weather.gov/wdtd/courses/woc/severe/mesoanalysis/how-to-hand-analyze/story_content/external_files/Hand%20Analysis%20Reference%20Guide.pdf) gives the main contour intervals. WX Viewer draws light, thin height lines with a dark outline so they remain legible over both the basemap and bright shading.

| Products | Decision |
|---|---|
| `vort_500mb` | Use native absolute vorticity in 10⁻⁵ s⁻¹. Leave values below 16 transparent. Start yellow, yellow-orange, orange, dark orange, red-orange, red and dark red at 16, 20, 24, 28, 32, 36 and 40. The final band is open-ended. Only height gets isolines. The reference is the [NCEP GFS example in the NWS Gaylord winter weather presentation, page 27](https://www.weather.gov/media/apx/spotter/Basics_Winter_Wx.pdf#page=27). |
| `mslp`, `psfc` | Label sea-level isobars every 4 mb from 1000 mb. Remove the intermediate 2 mb lines. Surface pressure uses 10 mb lines with a label every 20 mb because terrain gives it a larger range. See also the [WPC surface analysis example](https://www.wpc.ncep.noaa.gov/storm_summaries/event_reviews/2012-2013ColdSeasonArticle.pdf#page=50). |
| `gh_925mb`, `gh_850mb`, `gh_700mb`, `gh_500mb`, `gh_300mb`, `gh_250mb`, `gh_200mb` | Intervals in meters are 15, 30, 30, 60, 120, 120 and 120 respectively. Derive the extent from the field so extremes retain lines. Use [the NWS Louisville 300 mb example](https://www.weather.gov/media/lmk/soo/Flash_Flood_of_1989.pdf#page=2) for the jet-level spacing. Applying that spacing at neighboring levels and 15 m at 925 mb are local choices. |
| `temp_925mb`, `temp_850mb`, `temp_700mb`, `temp_500mb`, `temp_300mb`, `temp_250mb`, `temp_200mb` | Keep level-specific thermal ramps and display °C. Use dashed isotherms with blue below freezing, purple at freezing and red above. Mark freezing at 925 mb, every 5°C at 850 mb and every 10°C at 700 and 500 mb. These last two are intentionally sparse to keep height lines readable. At jet levels show heights over shaded temperature. |
| `wind_925mb`, `wind_850mb`, `wind_700mb`, `wind_500mb`, `wind_300mb`, `wind_250mb`, `wind_200mb` | Wind speeds and barbs use knots. Include 35 kt at 850 mb. Draw 50, 70 and 90 kt at 500 mb. At jet levels start at 100 kt and step by 25 kt within the plotted range. Keep the existing speed gradient. Solid height contours and dashed isotachs use 0.38 pt strokes. Draw barbs from 10 kt. Preserve lighter winds in the shading. |
| `wind_speed`, `wind_gusts`, `max_wind` | Keep mph shading with [NWS-style barbs in knots](https://www.weather.gov/hfo/windbarbinfo). Start barbs at 5 kt and keep shading down to calm. Gust direction comes from the sustained 10 m wind. HRRR maximum wind uses its own maximum-wind components. Speed-only inputs have no directional glyphs. |
| `omega_700mb` | Keep cool shading for negative pressure velocity, warm for positive, and mask magnitudes under 0.5 Pa/s. The legend identifies ascent and subsidence. |
| `frzlvl`, `pbl_height`, `lcl`, `gh_500mb_spread` | Use 1,000 ft freezing-level bands with labeled lines every 2,000 ft MSL, height shading in feet for boundary layer and cloud base, and a separate positive spread scale in meters for ensemble height variability. |

## Moisture, precipitation and aviation

| Products | Decision |
|---|---|
| `temp_2m`, `max_temp_1h`, `min_temp_1h`, `dewpoint_2m`, `dewpoint_850mb` | Retain °F thermal and moisture ramps for surface products and the separate dewpoint field. Only pressure-level air temperatures use the °C conversion. |
| `rh_2m`, `rh_500mb`, `rh_700mb`, `rh_850mb`, `cloud_cover`, `pwat` | Retain dry-to-moist RH and grayscale cloud fraction in percent. Precipitable water uses inches. Keep matching heights on pressure levels. |
| `ceil`, `visibility` | Use shades of magenta, red, blue and green. Transitions are 500, 1,000 and above 3,000 ft or 1, 3 and above 5 mi. The darkest shades distinguish very low values. See [AWC measurement thresholds](https://aviationweather.gov/cigvis/help.html) and [NWS aviation colors](https://www.weather.gov/media/arh/AAG_FAQ.pdf#page=3). Each field shows just its own measurement. |
| `reflectivity`, `refl_1km` | Use 5 dBZ bands from cyan through green, yellow, red and purple to white. The scale now starts where visible echoes begin, including the highest white band in point lookup. Compare [NWS reflectivity training](https://www.weather.gov/media/lwx/skywarn/Convectionforwebsite.pdf#page=63). |
| `precip_type`, `frozen_pct` | Preserve separate rain, snow, sleet and freezing rain families with intensity within each family. See the [NWS graphical forecast key](https://www.weather.gov/media/pah/WeatherEducation/Forecast%20Tutorial_version2015.pdf#page=11). Pink sleet distinguishes it from purple freezing rain. Frozen fraction keeps a percent scale. |
| `precip`, `precip_6h`, `precip_12h`, `weasd`, `snowfall` | Keep the water-equivalent scale with trace through heavy precipitation. Common low-end breaks align with the [WPC QPF examples](https://www.wpc.ncep.noaa.gov/hmt/ffair2020/Final_Report_2021_FFaIR_Experiment.pdf#page=15). This compact scale saturates earlier than the WPC heavy-rain chart. |
| `snow_depth`, `snow10_12hr`, `snow_10to1_6hr`, `snow_10to1_12hr`, `kuchera_6hr`, `kuchera_12hr` | Keep the separate blue-to-purple snow depth scale with breaks including 1, 2, 4, 8, 12 and 18 inches, also used as [WPC accumulation thresholds](https://www.wpc.ncep.noaa.gov/pwpf_24hr/wwd_24hr_probs_bck.php). The all-snow and variable-ratio estimates have different assumptions, described below. |

## Convection and ensembles

The [NWS Louisville index guide](https://www.weather.gov/lmk/indices) and [severe weather tip sheet](https://www.weather.gov/media/lmk/soo/SvrWx_Fcstg_TipSheet.pdf) provide context for instability, shear and helicity. No single index determines storm type or severity.

| Products | Decision |
|---|---|
| `cape`, `mlcape`, `mucape`, `cape_ml`, `cape_surface`, `cape_03km` | Keep yellow-to-deep-red positive buoyancy bands, starting at 250 J/kg for deep layers and 25 J/kg for shallow CAPE. |
| `cin`, `mlcin`, `mucin`, `cin_ml`, `cin_surface`, `lifted_index` | Keep the blue inhibition scale with weak inhibition masked and the diverging lifted index with negative values warm. |
| `srh_01km`, `srh_03km`, `efhl`, `shear_01km`, `shear_06km` | Match the SRH legend to the positive-only display from 25 m²/s², including breaks at 150 and 300. Match effective helicity by [NCEP 0.7.204](https://www.nco.ncep.noaa.gov/pmb/docs/grib2/grib2_doc/grib2_table4-2-0-7.shtml) when supplied. Shear starts at 5 kt. |
| `uh_02km`, `uh_03km`, `uh_25km`, `uh_03km_swath`, `uh_25km_swath` | Use a common 25 m²/s² floor. See the [NWS high-resolution guidance example](https://www.weather.gov/media/notification/tins/tin15-27hi_resw_aab.pdf#page=5). Rank opaque swath pixels by the source color table to preserve the strongest rendered signal. |
| `stp`, `scp`, `ship`, `dcp` | Use separate positive scales for each composite. The formulas in `FieldProcessor._compute_composites` are viewer proxies. Do not apply published SPC thresholds directly to them. |
| `hail`, `echo_tops`, `lightning`, `vil` | Show hail in inches from 0.25 with a yellow break at 1 inch, echo tops in feet, and VIL in kg/m². The [NCEP LTNG field](https://www.nco.ncep.noaa.gov/pmb/docs/grib2/grib2_doc/grib2_table4-2-0-17.shtml) is dimensionless. Display its first band at 0.01. The last hail and lightning bands are open-ended. |
| `cti`, `msi`, `smi`, `citi`, `cvi`, `llmt`, `ascent`, `hp_risk` | Retain viewer-specific diagnostic scales. No corresponding NWS color specification was identified for these definitions. |
| `cape_probability`, `precip_probability`, `refl_probability_40dbz`, `uh_25km_probability` | Retain a common 0–100% ramp for model probabilities. NWS categorical outlook colors refer to different products. |

## Point queries and interpretation

* Desktop hover, desktop clicks and phone taps use the nearest model cell for published whole-hour frames. The marker indicates that cell. The readout is sampled before display thresholds, contour smoothing, color quantization or symbol drawing. It can show a real, low value in an unshaded area. Archived non-wind fills and running-maximum UH swaths may show an image estimate marked ≈. Wind requires the source grid. Subhourly frames do not substitute the nearest whole hour.
* Grid-relative Lambert winds use the central meridian and standard parallels in the GRIB metadata. Earth-relative winds need no correction. Direction is the meteorological direction from which the wind blows. The barbs are spatially thinned and the fill is smoothed. Near sharp gradients the nearest cell can differ from an adjacent barb.
* Precipitation periods follow the selected lead. GFS uses a resetting six-hour bucket. The IFS and GDPS fields show run totals. The regional hourly fields use single-hour accumulations or differences between consecutive totals. The HRRR and RRFS rolling windows shorten near initialization.
* HRRR and RRFS use the [NWS Kuchera method](https://vlab.noaa.gov/web/forecast-guide/fog?page=numerical-methods-for-determining-snow-accumulation). For each forecast hour, find the warmest temperature T in kelvins from 2 m and the 25 hPa levels between 1000 and 500 hPa, excluding levels below local surface pressure. The ratio is 12 + (271.16 − T) at or below 271.16 K and 12 + 2(271.16 − T) above it, with a floor of zero.
* Multiply the model’s hourly snowfall water equivalent (accumulated HRRR WEASD or RRFS TSNOWP) by that hour’s ratio and sum the last 6 or 12 hours. Early frames cover only the elapsed time since initialization. A gap prevents a total for the affected window. The maps estimate new snowfall before settling or melting. Older runs without the `.kuchera-v1` marker retain their two-temperature Variable-Ratio Snow labels.
* GFS estimates new snowfall from the [0.25° forecast fields](https://www.nco.ncep.noaa.gov/pmb/products/gfs/gfs.t00z.pgrb2.0p25.f003.shtml). Difference APCP only within a six-hour bucket. Each step covers one hour through F120 and three hours thereafter. Use the snow share of precipitation-type flags at the wet endpoints. A change from rain to snow gives half credit. If both endpoints are dry, use the bucket CSNOW flag. Mixed precipitation and short events between samples are less certain.
* Multiply each step’s estimated snow water by 10 or use the Kuchera formula above with the ending 2 m temperature and all available above-ground GFS levels through 500 hPa. Only complete 6 h and 12 h windows are shown, starting at F006 and F012. GFS snow depth and snowpack water equivalent remain separate.
* [ECMWF IFS](https://www.ecmwf.int/en/forecasts/datasets/open-data) 00Z and 12Z runs use 3-hour steps through F144 and 6-hour steps from F150 through F360. For 10:1 snow, take the difference in cumulative snowfall water equivalent (`sf`) across a full 6 or 12 hours, convert metres to inches and multiply by ten. For Kuchera, difference each step separately, apply the ratio using 2 m and above-ground temperatures at 1000, 925, 850, 700, 600 and 500 hPa at the end of the step, then sum the inches. The 12 h total at F150 uses F138–141, F141–144 and F144–150. Both products start at the first full window.
* The `snow10_12hr` scenario multiplies all liquid precipitation by ten, including rain. ECMWF snowfall is liquid equivalent. ECMWF snow depth uses a 10 to 1 approximation from snow water equivalent.
* Missing cells remain transparent. Frozen percentage and echo tops discard negative missing flags. Zero probability, frozen percentage and quiet values of selected diagnostics leave the map visible.

## Verification and rollout

Palette version 6 adds stepped hail and lightning. Version 5 and earlier imagery retains its original continuous scales for these products. The December 16 02Z HRRR refresh covered 19 hours of eight wind products and nine scalar or contour products. The 01Z refresh covered the three surface wind products.

Checks used a rendered example of every product, a native field or derivation for 91 products, and the two UH swaths built from rendered hourly maxima. These are representative checks. They do not validate every model, forecast hour or derived formula. At HRRR 02Z F01 the desktop and phone point queries agreed at nine locations. For F01 and F05 respectively the median absolute differences between the sampled projected winds and the drawn 10 m wind barbs were 0.85° and 0.96° across 504 and 495 barbs.

Palette version 5 covers absolute vorticity, visibility and ceiling. Resumed runs keep their recorded color version. The 2026-12-15 18Z GFS run was rebuilt for every hour of vorticity and visibility. It has no ceiling product. Other contour changes apply as new images are rendered. Old images retain their original linework.

The catalog test checks each fill against the renderer and checks contour-only layers separately. The browser tests cover the palette requested by direct links. The mobile and desktop bars now use equal widths for discrete colors and position ticks by band, which keeps small amounts readable. Pixel queries on a stepped field recover a range. Exact values require the source grid.

```bash
.venv/bin/python -m unittest tests.test_regressions tests.test_model_webp -q
node tests/frontend.test.cjs
node tests/viewer.browser.cjs
```

## National Blend of Models

WX Viewer uses the 2.5 km CONUS grid from the [NCEP NBM inventory](https://www.nco.ncep.noaa.gov/pmb/products/blend/). The 00, 06, 12 and 18 UTC cycles provide both Core and QMD guidance. The viewer samples those feeds on the Core time axis, hourly through F048, every three hours through F192 and every six hours through F264. Individual products have shorter or sparser windows. The [NWS documentation](https://vlab.noaa.gov/web/mdl/nbm-documentation) describes the blend and available elements.

- The 49 fields include 23 deterministic maps, 11 event probabilities and 15 percentile maps. The 10th, 50th and 90th percentiles use the same units and colors as their corresponding temperature, gust, precipitation, snowfall or surface CAPE map. P50 is the median. Percentiles describe values at each cell and need not represent one physical storm.
- Event probabilities use the common probability scale. Each button gives the accumulation window or instantaneous threshold. Precipitation includes liquid-equivalent frozen precipitation. Accumulated snow uses the model’s snow amount. Snow level and the 0 °C isotherm are distinct quantities. Both use feet MSL and a common viewer-designed height scale.
- The native SNOWLR grid shows the potential snow-to-liquid ratio, even where precipitation is absent. Its viewer-designed colors run from warm shades for lower ratios through blue and purple for higher ratios. The 12 h snowfall total adds two consecutive 6 h ASNOW amounts from the same run. Both valid times, intervals and grids must match. The Blend supplies no temperature profile for a Kuchera calculation.
- Surface wind and gust maps display mph with barbs in knots from the 10 m direction. Gust percentiles carry no direction. Simulated reflectivity is the one-hour maximum at 1 km AGL. NBM provides no vertical profile in this selection.
- The weather-nbm timer checks the latest two six-hour cycles ten minutes after each job finishes. Its worker downloads individual byte ranges from [NOAA's public archive](https://registry.opendata.aws/noaa-nbm/), validates each GRIB message and valid time, and publishes lossless WebP maps. Core and QMD can arrive separately. The viewer reports a completed hour once both sources have processed the applicable fields. The job resumes on restart and uses the normal rendered and GRIB retention limits.
