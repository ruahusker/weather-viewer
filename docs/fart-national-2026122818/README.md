# National storm forecasts · December 28, 2026 at 18 UTC

**Private trial.** Both forecasts were sealed on Vibe at 18:25:43 UTC. The nominal first hour had 34 full minutes left before 19 UTC. Forecasts are valid at 19, 20, 21 and 22 UTC. See the [test design and results](../fart-llm-national-20261228.md).

[Download the forecast comparison](https://github.com/ruahusker/weather-viewer/raw/refs/heads/main/docs/fart-national-2026122818/forecast.html) and open the saved file in a browser. It runs offline. Swipe between the branches, step through the four hours, select a region and inspect all 11 products. [File receipt](forecast-gallery.json).

[Decisions](bands.json) · [Observed storm summaries](brief.json) · [Observation sources](observed.json) · [Plan](plan.json) · [M5 run](issued.json) · [Vibe seal](sealed.json) · [Operational comparison receipt](reference.json) · [Map receipts](rendered.json)

| Forecast field | Four-hour gallery |
|---|---|
| Composite reflectivity | [Agent plus physics](agent-reflectivity.png) · [Physics alone](physics-reflectivity.png) |
| Accumulated liquid equivalent | [Agent plus physics](agent-total_mm.png) |
| Kuchera snow accumulation | [Agent plus physics](agent-kuchera_mm.png) |
| Initial radar support | [Agent plus physics](agent-coverage.png) |

The 3 km numerical grids remain in private storage. These images are previews of the four hours. A cell at 0% initial support has no contribution from an initially radar-sampled particle. It can still have precipitation. The experiment uses no other forecasts as inputs. Do not use it for weather decisions.

[Supplementary radar coverage test](edge/comparison.png) · [Explanation and limits](../fart-llm-national-20261228.md#checking-the-coastal-arcs). Both main forecasts above remain unchanged.
