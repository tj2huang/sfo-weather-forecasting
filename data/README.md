# Weather inputs

Both files are compact extracts of publicly archived weather data from the Iowa Environmental Mesonet (IEM), retrieved December 12, 2026. The included observations span 2021–25. No API keys or network calls are needed to reproduce the study.

- **guidance.csv** contains the IEM [SFO daily high](https://mesonet.agron.iastate.edu/api/1/daily.json?station=SFO&network=CA_ASOS&year=2025), 9 a.m. Pacific decision time, KSFO [GFS MOS and NBM short-range guidance](https://mesonet.agron.iastate.edu/mos/), initialization times, the standard deviation and net revision of forecast highs across the prior 24 hours of eligible guidance, and the NBM XND spread field. GFS uses the maximum N/X slot and NBS uses TXN, with 00 UTC validity on the following UTC date. The earlier collection assumed a two-hour publication delay. In this snapshot every latest initialization is at least six hours before the decision. NBS field conventions changed in 2020, so we start in 2021.
- **reports.csv.gz** contains IEM [routine airport observations](https://mesonet.agron.iastate.edu/request/download.phtml) from 04:00 through 08:29 Pacific for SFO, HAF, OAK, SAC, SJC and LVK. IEM timestamps are UTC. The request used network CA_ASOS and report type 3. We use routine observations only. Delayed one-minute and five-minute archives are excluded.
- The optional [prepare.py](../prepare.py) documents extraction from the earlier project files. It requires those external archives only to rebuild the two bundled input files. The full modeling workflow starts directly from these two inputs.

## Feature engineering

The latest morning observation precedes 08:30 local time and may be up to 90 minutes old at that cutoff. Earlier snapshots shift that cutoff back one or three hours. Matched station pairs must be within 30 minutes. Within-station changes must span the requested interval within 30 minutes. These are observation times. Revisions and late messages could make a historical value unavailable in real time.

The baseline includes annual sine and cosine, NBM forecast, GFS minus NBM, both 24-hour net revisions, NBM minus observed SFO temperature, SFO temperature minus dew point, low ceiling, wind speed and its westerly component, HAF and OAK temperatures relative to SFO, and Sacramento minus SFO sea-level pressure.

| Group | Additional features |
|---|---|
| Clouds | SFO low ceiling three hours earlier, current capped ceiling and visibility, HAF and OAK low ceiling flags |
| Warming | One- and three-hour SFO temperature changes and three-hour dew point change |
| Flow | Three-hour changes in SFO westerly wind, SFO sea-level pressure and Sacramento minus SFO pressure |
| Inland | SJC, LVK and SAC temperature minus SFO temperature |
| Guidance | NBS XND, absolute model disagreement and the two 24-hour forecast standard deviations |

Temperatures use °F, pressure uses hPa, wind uses knots and visibility uses statute miles. Positive westerly wind comes from the west. The ceiling is the lowest broken, overcast or vertically obscured layer. Low means at most 2,000 feet. The continuous ceiling is capped at 5,000 feet, with reported skies lacking a qualifying base assigned the cap. Absent sky reports stay missing. Missing predictors are imputed from the training fold. See [missing counts](../results/missing.csv).
