# Northeast forecast strips · 28 December 2026 at 17Z

**Private, unverified forecasts.** Each row links to the same four valid hours, from 18Z through 21Z on the 3 km grid. Open an image and zoom to read the city labels. See the [case and results](../fart-llm-northeast-20261228.md).

| Field | With agent decisions | Same calculation without decisions |
|---|---|---|
| Composite reflectivity | [Agent + physics](graphics/agent-reflectivity.png) | [Physics alone](graphics/physics-reflectivity.png) |
| 1 km reflectivity | [Agent + physics](graphics/agent-refl_1km.png) | [Physics alone](graphics/physics-refl_1km.png) |
| Hourly precipitation | [Agent + physics](graphics/agent-precip_mm.png) | [Physics alone](graphics/physics-precip_mm.png) |
| Total precipitation | [Agent + physics](graphics/agent-total_mm.png) | [Physics alone](graphics/physics-total_mm.png) |
| Hourly snow water | [Agent + physics](graphics/agent-snow_water_mm.png) | [Physics alone](graphics/physics-snow_water_mm.png) |
| 10 to 1 snowfall | [Agent + physics](graphics/agent-snow10_mm.png) | [Physics alone](graphics/physics-snow10_mm.png) |
| Kuchera snowfall | [Agent + physics](graphics/agent-kuchera_mm.png) | [Physics alone](graphics/physics-kuchera_mm.png) |
| 2 m temperature | [Agent + physics](graphics/agent-temp_c.png) | [Physics alone](graphics/physics-temp_c.png) |
| 2 m dew point | [Agent + physics](graphics/agent-dew_c.png) | [Physics alone](graphics/physics-dew_c.png) |
| 2 m wet bulb | [Agent + physics](graphics/agent-wet_c.png) | [Physics alone](graphics/physics-wet_c.png) |
| Initial radar support | [Agent + physics](graphics/agent-coverage.png) | [Physics alone](graphics/physics-coverage.png) |

**Coverage** shows the fraction of the arriving pattern supported by measured radar at the start. Offshore gaps can create false dry areas. The 1 km layer is a proxy. Temperature and dew point do not use the agent corrections. All precipitation totals include melted snow. Both snowfall fields accumulate from the start.

## Audit records

- [Locked method](plan-2026122817.json), [sensors](observed-2026122817.json) and [weather-specific decisions](bands-2026122817.json)
- [M5 computation](issued.json), [Vibe receipt](sealed-2026122817.json) and [PNG fingerprints](graphics/rendered.json)
- [Separate downstream r29a capture](reference.json)
