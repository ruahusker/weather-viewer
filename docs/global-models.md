# Global forecast feeds

| Viewer model | UTC cycles | Forecast hours | Grid |
|---|---|---|---|
| ECMWF IFS | 00, 12 | 0–144 every 3 h, 150–360 every 6 h | 0.1° (about 11 km north to south) |
| AIFS Single | 00, 06, 12, 18 | 0–360 every 6 h | 0.25° |
| AIGFS | 00, 06, 12, 18 | 0–384 every 6 h | 0.25° |
| EPS | 00, 12 | 0–144 every 3 h, 150–360 every 6 h | 0.25° |
| GEFS | 00, 06, 12, 18 | 0–240 every 3 h, 246–384 every 6 h | 0.25° surface through F240, 0.5° upper air and extension |

## Inputs and units

[ECMWF Open Data](https://www.ecmwf.int/en/forecasts/datasets/open-data) supplies IFS, AIFS and EPS. IFS downloads the 0.1° surface and pressure files separately. The viewer crops the native grid with a margin around the US map. Completed 0.25° archives retain their original metadata and data. The two resolutions use separate forecast and Kuchera caches.

IFS and AIFS report cumulative snowfall water equivalent in metres and kg/m² respectively. For the 10:1 maps, difference the endpoints of the 6 or 12 hour period and convert to inches of snow. For Kuchera, calculate a snow ratio for each model interval using the temperature profile from 2 m through 500 hPa and surface pressure to exclude underground levels. Sum only complete windows.

EPS uses ECMWF's post-processed means, spreads and 24-hour precipitation probabilities. Those probability maps start at F024 and advance every 12 hours. The 2 m temperature statistics and 850 hPa height contours use 50 perturbed members. The daily snow probabilities use the same member set. Difference each member's cumulative snow water over 24 hours before applying a 10:1 ratio and counting members reaching 1, 3, 6, 12 and 18 inches. Any missing member invalidates that cell. Each cached EPS step contains numeric grids for both rendering and point sampling.

[NOAA NOMADS](https://nomads.ncep.noaa.gov/) supplies AIGFS. Keep six-hour precipitation amounts and skip the duplicate cumulative record. The 6 and 12 hour Kuchera and 10:1 snowfall maps are experimental. AIGFS has no snow-specific input. At each six-hour endpoint, take the warmest of the 2 m and 1000, 925, 850, 700, 600 and 500 hPa temperatures. Omit pressure surfaces below the matching GFS analysis terrain. The GFS supplies only terrain. The forecast temperatures, heights and precipitation all come from AIGFS.

Count the full six-hour precipitation as snow only if both endpoint profiles are at or below freezing. Use the ending profile for the Kuchera ratio. Add two complete six-hour increments for a 12-hour map. This screen can miss transitions within a period and overstate or understate totals in mixed precipitation or complex terrain. Keep the Experimental label on selectors, maps, comparisons and point values.

[NOAA GEFS](https://registry.opendata.aws/noaa-gefs/) supplies the 0.5° ensemble mean and 500 hPa height spread after F240. Surface dew point, gusts and surface CAPE are arithmetic means of the control and 30 perturbed forecasts. Cache the combined hour only after verifying the member IDs, grid and time. Completed legacy runs ending at F240 stay available.
