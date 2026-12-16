# Market plan: forecast the settlement, price it against the market

**SFO daily high · follow-up to [Lab 06](LAB06.md) · code ready, waiting for market data**

The labs corrected the National Blend of Models (NBM) at 9 a.m. A trade pays on the gap between our probability and the market price at the moment we trade. This plan keeps the settled high as the target. It replaces NBM with the **market price as the baseline**, adds the **market's own pricing error** as a predictor, and **scores every source by hour** in probability and trading terms. [market.py](market.py) implements all three. It runs once the files described in [data/market/README.md](data/market/README.md) exist.

## 1. What a sample of the market showed

We pulled the series list for KXHIGHTSFO and hourly prices and trades for December 12–14, 2026 from the public Kalshi API.

- **History is short.** The first event was January 14, 2026, so 337 events were listed through December 16. On **August 14, 2026** the source changed from the NWS climate report to **The Weather Company** (weather.com/kalshi). Only 125 events use the current rules. Our weather inputs span 1,826 days.
- **Each event trades for about 41 hours.** Six bins, 2°F wide with two open tails, open at 7 a.m. Pacific the day before and close at 11:59 p.m. PST. Prices move in 1¢ steps on a continuous order book.
- **Settlement arrives the next morning.** The three events settled between 7:06 and 7:11 a.m. Pacific the following day, so yesterday's result is usually known at 9 a.m. but not at midnight.
- **Liquidity is thin.** Between $2.7k and $12k traded per day.

| Event | Trades | Notional | Winning bin at 9 a.m. | 9 a.m. market mean | Settled | Contracts traded after noon |
|---|--:|--:|--:|--:|--:|--:|
| Dec 12 | 1,219 | $2,716 | 74¢ | 57.6°F | 57°F | 54% |
| Dec 13 | 1,616 | $4,347 | 63¢ | 57.5°F | 57°F | 41% |
| Dec 14 | 3,392 | $12,034 | 35¢ | 60.9°F | 59°F | 82% |

The market mean comes from the Gaussian fit in section 3. On all three days the 9 a.m. market was centered warm. Three days show only that the quantity is measurable, not that it persists.

**On December 14 the late trading was about measurement.** The routine hourly reports peaked at 14.4°C (58°F). From 4 to 8 p.m. the market priced "58° or below" at 98–99¢. At **8:44:32 p.m.** one sweep lifted "59° to 60°" from 6¢ to 86¢ within a second. The 5-minute ASOS report stamped 8:45 p.m. showed 15°C (59°F), an evening peak between hourly reports. The 9:56 p.m. report's 6-hour maximum confirmed 15.0°C. The event settled at 59°F. Someone traded on near-real-time data within seconds.

## 2. What changes

1. **The target stays the settled high.** Each day is a new contract on a physical outcome. Yesterday's price says nothing about today's weather that yesterday's forecast did not. What can carry over is the market's **bias**.
2. **The market price becomes the baseline.** The model predicts the settled value from the market's current distribution plus weather information. With about 300 days, the blend has two weights per hour.
3. **Time of day becomes an input.** Information arrives in phases: the day-before forecast, the morning marine layer, the running maximum in the afternoon, then reporting in the evening. Edge, if any, differs by phase.
4. **Scores include trading.** Log loss and Brier score against the market at the same snapshot, plus profit after spread and fees at quoted prices.

## 3. What market.py computes

Every source produces probabilities on that snapshot's own six bins.

| Source | Definition | Fitted on |
|---|---|---|
| `market` | Bid–ask midpoints normalized to sum to one. Missing bid counts as 0, missing ask as 1. | Nothing |
| `market_normal` | Discretized Gaussian fitted to `market`, giving `market_mu_f` and `market_sd_f` in °F. | That snapshot only |
| `debiased` | `market_normal` shifted by a predicted **market pricing error** | Earlier settled events at the same hour |
| `corrected` | `debiased` plus the gap between model and market means | Same, where a model forecast exists |
| `model` | Weather model's Gaussian on the market's bins, censored at the morning high | Supplied forecasts |
| `pool` | Logarithmic pool of `market` and `model`, shrunk toward the market | Earlier settled events at the same hour |

**Market pricing error.** For each settled day, `settled_f − market_mu_f` at 9 a.m. Pacific. Each snapshot gets the most recent error, its age in days, and the means of error and log loss over the last seven days. Only days whose `settlement_ts` precedes the snapshot count, so the features update as soon as results arrive.

**Gaussian fit.** A bin bid at 0 and offered at 1¢ still has a 0.5¢ midpoint, and a Gaussian can only match six such bins by widening. The fit therefore adds a constant 0.005 per bin. Means stay within 3°F of the ladder's outer edges and standard deviations between 0.3 and 8°F. When almost all mass sits in one open tail, as on December 14 at 6 p.m., the fitted mean is weakly identified. The pricing error therefore uses 9 a.m.

**Pool.** `log p ∝ a·log p_market + b·log p_model` per bin, with penalty 10·((a−1)² + b²). Weight `b` near zero means the model adds nothing to the price.

**Debiasing.** Ridge regression of `settled_f − market_mu_f` on standardized inputs. Penalty 30 on slopes, unpenalized intercept. The intercept alone measures a constant market bias.

**Walk-forward rules.** Refit monthly and separately for each snapshot hour. A month's parameters use only events settled before that month's first snapshot of the same source. Fits start once 60 settled days exist at that hour. All hyperparameters are fixed in the module.

**Trading rule.** Buy YES at the ask or NO at one minus the bid when expected value per contract, after fees, exceeds 3¢. Fees follow Kalshi's quadratic schedule, 0.07 × contracts × P × (1 − P), rounded up to the cent for an order of 10 contracts. Verify the rate before relying on it. Each source, hour and bin is treated as a separate one-snapshot strategy. Days without a trade count as zero.

**Scores.** Log loss of the realized bin and Brier score summed over bins, after flooring probabilities at 0.001. Differences against `market` use the same snapshots with 10,000 paired resamples of 14-snapshot blocks, as in the labs. Calibration groups market prices into buckets within five time windows to test for long-shot bias.

```sh
python market.py                                  # market-only sources
python market.py --model forecasts.csv            # adds model, corrected and pool
python -m unittest -v test_market
```

Outputs go to `results/market_*`: snapshot features, bin probabilities, scores by source and hour, paired contrasts, calibration, trades and fitted weights. The tests run on a synthetic market centered 1°F cold, with settlements at 7:10 a.m., and check bounds, gaps, fit recovery, time availability, the monthly embargo and fees.

## 4. Steps

1. **Market alone.** Needs only `data/market`. How well does the price forecast at each hour? Do long shots win less often than their price? Does `debiased` beat `market_normal`, meaning the market's pricing error persists? None of this touches the weather model, so 2026 stays fresh for step 2.
2. **Frozen Lab 06 model at 9 a.m.** Needs 2026 weather inputs in the existing `data/guidance.csv` and `data/reports.csv.gz` formats. `features.build` checks for 2021–25. Extending it is a deliberate change at this step. Run the Lab 06 kernel mean and weather spread unchanged and pass the forecasts with `--model`. Score `model`, `corrected` and `pool` against `market` **once**.
3. **Hourly decisions.** `features.snapshot` already accepts any cutoff. Build one row per date and hour with the high so far, hour of day and latest NBM run. Keep the same target. Score by hour to find where any edge lies.
4. **Late-day measurement, optional.** Model the chance that the official maximum exceeds the highest hourly report by 1°F or more, using 5-minute ASOS data. December 14 shows this is a speed race, so pursue it only if the edge survives a realistic delay.

## 5. Settle before looking at results

- Report NWS-settled and Weather Company-settled events separately. The current contract is the second.
- Keep the hyperparameters above for step 2. Record any change, and the reason, before rerunning.
- Suggested bar for trading: at 9 a.m., `pool` or `corrected` beats `market` on log loss with an interval excluding zero, **and** the daily profit interval after fees is above zero on Weather Company-settled events.
- Hourly candles give the top of book at the hour's end without size. Fills of 10 contracts at that price may not exist. Snapshots at different hours on one day are not independent bets.
- The labs trained on the IEM daily high. Settlement now uses The Weather Company's value for the same station, and the two can differ by rounding or by when the peak was recorded.
