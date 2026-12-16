# How much should we trust a 68°F forecast?

**SFO daily high · Lab 06 · 9 a.m. Pacific · 1,096 days in 2023–25**

On July 26, 2023 and February 28, 2025, the National Blend of Models (NBM) called for 69°F. Our corrected forecasts were 67.9°F and 68.2°F. The model put **42.8%** on a 67–68°F high in July and **27.8%** on that same range in February. The second morning carried more uncertainty.

The new mean reduced squared error **12.3%** against the previous lagged tree benchmark. Allowing the spread to change each day improved probability scores in each year. These are development results. The historical highs come from Iowa Environmental Mesonet (IEM), and the six bins are illustrative. We have yet to compare forecasts with exchange results or prices.

![Two daily distributions and calibration by predicted spread](results/distribution.png)

## 1. Improve the mean first

The model learns a correction to the NBM high. Kernel ridge regression combines linear effects with smooth comparisons to similar mornings. A separate curve for the Sacramento minus SFO pressure difference lets the model borrow information across days with similar pressure gradients even if the rest of the weather differs.

| Model | RMSE °F | MAE °F | 2023 RMSE | 2024 RMSE | 2025 RMSE |
|:--|--:|--:|--:|--:|--:|
| GAM with lag 2 | 2.321 | 1.785 | 2.364 | 2.471 | 2.112 |
| GAM with inland temperatures and lag 2 | 2.303 | 1.767 | 2.348 | 2.437 | 2.111 |
| Prior trees with lag 2 | 2.279 | 1.740 | 2.252 | 2.394 | 2.187 |
| Kernel with original 14 inputs | 2.264 | 1.732 | 2.287 | 2.394 | 2.102 |
| Kernel with expanded weather | 2.158 | 1.650 | 2.199 | 2.285 | 1.979 |
| **Kernel with weather and prior highs** | **2.135** | **1.633** | **2.180** | **2.283** | **1.925** |

The selected kernel improved mean squared error by 0.637 °F² against lagged trees. The paired 95% block interval for new minus old was **−0.933 to −0.366 °F²**. The largest gain came in 2025. The overall signed error was −0.049°F, meaning a slight warm forecast bias.

- **Most of the improvement survives without prior highs.** The expanded weather inputs cover inland temperatures, same-morning warming, winds at five stations, day-to-day changes in the forecast and remaining warming, and deviations of forecast high, morning temperature and dew point from their previous 14-day means. If access to earlier highs is uncertain, use the weather-only fit.
- **Prior highs helped further.** The final model uses the NBM error two days ago, today's forecast minus that high, a seven-day average NBM error ending two days ago, and warming from morning to high two days ago. The incremental MSE change was −0.099 °F², with an interval of −0.204 to −0.005.
- **Pressure deserves its own curve.** Removing just the dedicated curve raised RMSE to 2.168°F. Adding an explicit pressure-by-season term gave 2.139°F. The interaction showed no clear benefit. For the previously flagged 60 October–December mornings with pressure difference at least +1 hPa, the warm bias fell from 2.11°F for lagged trees to 1.52°F. This remains a weak spot.
- **The earlier GAM question remains open.** Adding inland temperatures to the lagged GAM changed MSE by −0.084 °F², with an interval of −0.190 to +0.018.

## 2. Forecast the size of the miss

For each month, we fit a regularized regression for log variance on **earlier walk-forward errors** of the selected mean. Each historical forecast used only the data available under the same replay rules. The first such forecasts are from July 2021. A constant spread refits one scale per month. The XND model uses just NBM's spread field. The weather model adds the NBM high, its anomaly, remaining warming, model disagreement, local and regional wind speed, and variability of both guidance series over the preceding 24 hours.

| Spread and shape | CRPS °F | Integer log loss | Six-bin Brier | Six-bin log loss |
|:--|--:|--:|--:|--:|
| Constant, Gaussian | 1.1691 | 2.1776 | 0.7221 | 1.4309 |
| XND only, Gaussian | 1.1612 | 2.1569 | 0.7167 | 1.4137 |
| **Weather, Gaussian** | **1.1546** | **2.1328** | **0.7114** | **1.3954** |
| Weather, Student t with 8 degrees of freedom | 1.1541 | 2.1300 | 0.7111 | 1.3948 |

Lower scores are better. CRPS sums squared cumulative probability errors across integer thresholds. Brier sums squared errors across the six probabilities for each day. Log loss is the negative natural log of the probability assigned to the realized high or bin. Each day counts once.

**Keep the weather-dependent Gaussian as the working model.** Compared with constant spread, its CRPS change was −0.01455°F (95% interval −0.02175 to −0.00686) and its Brier change was −0.0108 (−0.01615 to −0.00526). Relative to XND alone, the CRPS interval just includes zero. Student t scored slightly better in aggregate, but all four intervals against the weather Gaussian include zero. There is little evidence here to choose between their tails.

**Calibration.** The highest-probability bin averaged 37.4% and won 38.6% of days. The inclusive 5th–95th percentile ranges contained 94.8% of highs, compared with 93.9% probability assigned after rounding. The widest fifth had a predicted root mean variance of 3.00°F and realized RMSE of 2.80°F. Check for overly wide distributions on new days before recalibrating.

## 3. Convert a forecast into integer bins

Use each bin's **inclusive integer upper endpoint** in ascending order. The last bin gets all remaining probability. For example, the first two bins below cover 64°F or lower and 65–66°F. The last covers 73°F or higher.

```python
from distribution import probabilities
p = probabilities([64, 66, 68, 70, 72], mu=67.885, sd=1.726, floor=61)
print(p.round(3))  # [0.025 0.186 0.428 0.296 0.061 0.004]
```

The example uses the July forecast with rounded parameters. The CDF uses half-degree boundaries. Any mass below the rounded maximum of SFO's available 04:00–08:29 observations moves to that maximum. The archived high was at least this large throughout the sample. Verify that convention against the settlement window before using this floor elsewhere.

In `results/distribution_predictions.csv`, pass `location_f`, `weather_sd_f` and `morning_high_f` as the three model parameters. The columns `expected_high_f` and `sd_f` describe the resulting integer distribution. Its expected high achieved 2.130°F RMSE against the original proxy. The saved `upper_1` through `upper_5` are the morning NBM high plus −5, −3, −1, +1 and +3°F. The six probabilities are `p1` through `p6`. Actual event boundaries must come from the contracts.

## 4. Replay rules and next test

- We fit monthly using expanding training data from January 2021 through two days before the first of each month. The saved `last_label` records this fit cutoff. Daily lag inputs update through forecast day minus two. Archived observation times precede 08:30 Pacific. Actual receipt and revision times remain unverified.
- The kernel combines a constant of 10, a linear kernel weighted 0.1, a Gaussian kernel weighted 3 with squared length scale equal to the feature count, and a unit Gaussian kernel on the pressure difference. Ridge penalty is 4. Training medians, standardization and clipping follow Lab 05.
- The scale fit minimizes summed Gaussian negative log likelihood with a ridge penalty of 100 on slopes. Before binning we subtract 1/12 °F² as an approximate rounding variance and impose a 0.5°F minimum latent standard deviation. The integer scoring grid runs from −50 to 180°F with tails pooled at its endpoints. Mean scores use unrounded IEM highs. Probability scores round to the nearest degree, affecting six scored dates.
- Intervals use 10,000 paired resamples of nonoverlapping 14-day blocks, including the partial final block. We explored features, kernels, blends and lag adjustments on these years. Intervals describe the realized forecasts and omit refitting and selection uncertainty.
- **Next test.** Preserve the specification and check on fresh dates with archived arrival times, verified CLISFO outcomes and actual KXHIGHTSFO boundaries. Compare the lagged trees, weather-only fallback, full kernel and matched-time market probabilities on the same events. The replay used no 2026 observations, execution prices or trading returns.

## Reproduce offline

Use the project dependencies and run from the repository root. The two model scripts can run independently. The distribution script regenerates the mean history including warm-up.

```sh
python mean.py
python distribution.py
python forecast_figure.py
python -m unittest -v
```
