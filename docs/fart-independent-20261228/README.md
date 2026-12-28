# Independent reflectivity decision · December 28, 2026

**Keep r29a live.** The regional coverage experiment passed 16 of the 17 required checks. It predicted rain in more of the right neighborhoods and reduced lingering echoes. The share of predicted 20 dBZ echoes that were false rose from 76.98% to 77.45%. The rule requires that share to stay flat or fall. The reduced sample gave the same decision. This decision was recorded at 18:54:27 UTC before the external comparison.

## What was tested

The fixed `survival-constant` candidate estimates the area of moderate returns separately from their location. It limits how much intensity can change near existing forecast rain and leaves strong echoes intact. See [development](../fart-reflectivity-review-20261228.md), [decision rules](../fart-echo-lifetime-20261227.md#release-criteria), [implementation](../../scripts/fart_unified/blind_score.py) and [results](report.json). This is separate from the [four-hour agent experiment](../fart-llm-national-20261228.md).

The two versions issued 10,080 three-kilometer radar scenes across 30 historical launches spanning 30 week blocks in 2026. Both were complete before retrieval of verifying radar. There were 9,783 available scans at 106 sites, including 5,775 from F36 to F60. Excluding 164 three-hour sequences near previous radar exposure left 9,306 measured scenes, including 5,511 late ones. These are overlapping checks of the same forecasts. No substitution was made for missing radar. No external forecast was used for training, input, selection or truth.

## F36–60 on measured radar

Unless noted, scores use the 20 dBZ threshold. Fractions Skill Score measures neighborhood agreement on a scale where one is perfect. Intervals for the change use 8,000 paired resamples by week. The two false-alarm rules use different denominators. Percentage changes in the last column are percentage points.

| Measure | r29a | Candidate | Change and 95% interval |
|---|---:|---:|---:|
| 33 km neighborhood skill | .16154 | .17955 | +.01801 [+.00327, +.04200] |
| 33 km at matched wet area | .31002 | .31223 | +.00221 [+.00005, +.00344] |
| 99 km neighborhood skill | .21839 | .25751 | +.03912 [+.01235, +.08475] |
| Detection at the exact cell | 6.24% | 7.26% | +1.020 [+.281, +1.844] |
| Critical success index | .05161 | .05810 | +.00649 [+.00096, +.01380] |
| False cells per 1,000 measured clear | 11.33 | 13.55 | +2.213 [+.907, +3.625] |
| **False share of forecast echoes** | **76.98%** | **77.45%** | **+.473 [−2.971, +2.302]** |
| One-hour lingering | 47.01% | 45.84% | −1.173 [−1.972, −.064] |
| One-hour retention | 53.24% | 52.47% | −.777 [−.995, −.236] |
| Two-hour lingering | 31.41% | 30.83% | −.576 [−1.171, +.276] |
| Two-hour retention | 42.41% | 41.95% | −.468 [−.608, −.210] |

The false share interval includes both improvement and harm. The predeclared rule uses the point estimate, which failed. The point estimate for extra false coverage passed the owner's +3 limit, though its interval crosses +3. A higher neighborhood score does not imply correct individual storms.

There were 41,305,794 measured cell-hours, of which 2,129,328 met the threshold. The challenger made **21,727 more hits and 86,716 more false calls**. Among locations without the original weather support, 23,022 of the 115,279 new predictions verified. In the remaining locations it lost 1,295 hits and removed 5,541 false calls. The main weakness is still finding where precipitation develops. Strong returns of at least 35 dBZ were protected by design. The two forecasts shared just 3,255 hits in 431,870 observed strong cells.

## Checks outside the primary group

- Removing previously exposed windows gave a late placement gain of .01761 [+.00291, +.04135], +2.118 false per 1,000 and a .376 point increase in false share. The same one of the 17 conditions failed.
- The F13–35 placement gain of .00239 had a 95% interval of −.00361 to +.00861. F13–15 scores were unchanged.
- At F36–47 the late false share rose .671 points. At F48–60 it fell .032 points. These groups are descriptive. Choosing a subset of hours for release would require an untouched test.
- Do not fit on these outcomes or select another version against this reserve. The deployment budget, station verification and geographic continuity checks still matter for any future release.

[Locked method](method.json) · [Completed forecasts](receipt.json) · [Precommitment](precommit.json) · [All scores and checks](report.json) · [Inventory and checksums](../fart-storm-formation-20261228.md#verified-independent-radar-archive-at-1852-utc)

## Look at the actual forecasts

[Download the radar comparison](https://github.com/ruahusker/weather-viewer/raw/refs/heads/main/docs/fart-independent-20261228/review/review.html) and open the saved file offline. It shows the median change, largest gain and largest loss among 947 eligible wet sequences. The median example missed the echoes in both versions. These [selected examples](review/examples.json) illustrate behavior. They are a small subset of the [recounted test](review/recount.json).

An independent calculation with integer neighborhood totals verified the results. Leaving out each of the 30 launches in turn gave 33 km placement gains from .01521 to .02853 on the main schedule, and .01468 to .02845 on the reduced schedule. The difference between the two schedules did not decide the outcome.

## Surface reports after the decision

The [independent station check](surface.json) used 27,126 late station-hours at 415 ASOS locations with measured radar and two usable routine reports spanning the scan. An indicator counted if either report recorded wet weather. Gauge support required at least .01 inch in either hour. The brackets help when a station reports just before a scan. They also allow rain from a different part of the hour.

| At the station cell | Count | Wet report | Measurable rain |
|---|---:|---:|---:|
| All measured radar echoes at 20 dBZ | 1,537 | 1,124 | 912 |
| r29a and radar both wet | 127 | 124 | 104 |
| Candidate and radar both wet | 159 | 133 | 113 |
| New forecasts with a matching radar echo | 33 | 10 | 9 |
| Of those, outside the original support | 29 | 6 | 5 |

The 33 added radar matches and one lost match gave 32 net additional matches. The newly matched echoes rarely had the same surface support as the original hits. An elevated echo, a weak return, a narrow miss or an artifact can all produce this pattern. A point gauge alone cannot decide which explanation applies. See the [station method](../../scripts/fart_unified/blind_stations.py) and the separate [comparison with HRRR](../fart-forecast-comparison-20261228.md). Neither influenced the release decision.

## Stricter radar check after the decision

**Keep r29a live.** The [supplementary replay](sensitivity90/report.json) finished at 20:00 UTC. It retained the original radar coverage, sites, times, forecasts and acceptance criteria. A stricter 0.90 correlation-coefficient screen was applied to the verifying radar. Lower correlation can indicate non-weather returns, but mixed precipitation can also have lower correlation. This is a sensitivity test. It cannot change the release decision.

| F36–60 at 20 dBZ | Original radar | Stricter screen |
|---|---:|---:|
| r29a → candidate, 33 km FSS | .16154 → .17955 | .16915 → .17729 |
| FSS change, paired 95% interval | +.01801 [+.00327, +.04200] | +.00814 [−.00187, +.02542] |
| Equal-area FSS change | +.00221 | +.00191 |
| Detection | 6.24% → 7.26% | 6.74% → 7.36% |
| False share | 76.98% → 77.45% | 77.07% → 78.91% |
| Extra false calls per 1,000 clear | 2.213 | 2.445 |

The stricter score gain is smaller and its interval includes zero. The false share still increases. The 5,511 separated frames also show a +.00802 change with a 95% interval of −.00203 to +.02518. At [surface stations](surface90.json), the screen removed 14 of the 33 added radar matches. All 10 wet reports and all nine measurable gauge matches among the original additions remained. Neither score is a new independent test.

The [reader](../../scripts/fart_unified/blind_quality.py) revisited 5,029 original native volumes with possible 20 dBZ hits. Two scans contained identical azimuths and gave different ray choices between hosts. The [reproduction check](../../scripts/fart_unified/recover_radials.py) requires identical source checksums, geometry and **every** stored value in both layers before accepting a tie order. [Yuma](sensitivity90/ties/YUX-495572.json) reproduced 12,584 cells after reversing tied azimuths. [Tucson](sensitivity90/ties/EMX-494928.json) required the scalar order, reproducing 12,578 cells. The raw data, original verification files and operational radar code were unchanged.
