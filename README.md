# Forecasting the daily high at San Francisco International Airport

**Follow-up · [Lab 06 — mean and distribution forecasts](LAB06.md) · [Download PDF](results/SFO-Lab-06.pdf)**

**Next · [Market plan](MARKET.md): score forecasts against Kalshi prices by hour, with the market's own pricing error as a predictor.**

Kernel ridge reduced RMSE from 2.279°F for lagged trees to 2.135°F in the same development replay. The [daily forecasts](results/distribution_predictions.csv) include uncertainty, quantiles and six illustrative bin probabilities.

**How much can an interpretable model improve a professional weather forecast at 9 a.m.?**

A generalized additive model (GAM) reduced mean squared error by **5.3%** versus ridge regression using the same 14 predictors. The clearest nonlinear pattern is in the Sacramento–SFO pressure difference. Adding three inland temperatures helped the GAM more than any other feature group, but its incremental benefit is uncertain.

[Walk through the notebook](analysis.ipynb) · [See every forecast](results/predictions.csv) · [Explore the data definitions](data/README.md)

## 1. Change the model, keep the inputs fixed

Each fit estimates a local correction to the National Blend of Models (NBM) forecast. The target is the observed daily maximum at SFO. We train on an expanding history starting in 2021 and score 1,096 consecutive days in 2023–25. Each month uses training labels through two days before the first of that month. All results are development estimates.

| Model | RMSE °F | MAE °F | 2023 RMSE | 2024 RMSE | 2025 RMSE |
|---|---:|---:|---:|---:|---:|
| Raw NBM | 2.649 | 1.981 | 2.422 | 2.835 | 2.672 |
| Ridge | 2.422 | 1.855 | 2.395 | 2.571 | 2.291 |
| GAM | 2.357 | 1.805 | 2.392 | 2.492 | 2.176 |
| Boosted trees | 2.310 | 1.760 | 2.278 | 2.392 | 2.257 |

The GAM estimates one curve per continuous weather variable. Each curve shows the feature's contribution to the NBM correction, centered on its training average. **Teal shows the December 2025 fit** and gray shows earlier fits. The overlapping histories make these curves dependent.

![Pressure, remaining warming and wind contributions to the high forecast](results/effects.png)

The fitted pressure contribution peaks near −0.4 hPa. Both tails pull the high down, a pattern a single linear slope cannot express. Among 60 October–December mornings with a gap of at least +1 hPa, the mean warm miss fell from 3.05°F to 2.43°F. That subgroup came from an earlier exploration of these dates. The remaining seasonal bias deserves a new test on fresh dates.

## 2. Change the inputs, keep the model fixed

Each group enters **separately** on top of the baseline. The final row combines all five groups. We repeat the same experiment for ridge and boosted trees. No lagged outcomes enter this comparison.

![Estimated change in GAM mean squared error by feature group with paired block intervals](results/features.png)

The inland group adds San Jose, Livermore and Sacramento temperatures relative to SFO. GAM RMSE fell from 2.357 to 2.333°F. Most of that gain occurred in 2024. The mean squared error change was −0.111 °F² with a 95% paired block interval of −0.232 to +0.006 °F². All five individual GAM intervals include zero. The results support a prospective check of inland temperatures before making them permanent.

A separate [lag experiment](results/lag_scores.csv) augments each original model with its own signed forecast error from two days earlier. GAM RMSE fell to 2.321°F. Boosted trees with the same adjustment achieved 2.279°F. This experiment assumes the earlier outcome had arrived in time.

## Reproduce offline

Use Python 3.11 or 3.12 with the dependencies below. Run from the project root. The archived weather inputs are included. The notebook reads the saved results by default.

```sh
python -m pip install -r requirements.txt
python study.py
python lag.py
python figures.py
python -m unittest -v
```

- [features.py](features.py) matches routine airport reports by timestamp, constructs the 14 original predictors and defines five feature groups.
- [study.py](study.py) fits 21 specifications across 36 months. It saves [scores](results/scores.csv), [contrasts](results/contrasts.csv), centered spline contributions and [missing counts](results/missing.csv).
- [lag.py](lag.py) uses historical walk-forward errors from July 2021 onward. Each monthly slope is estimated through the same training cutoff by regression through zero. The original errors stay separate from the adjusted series.
- [market.py](market.py) scores market prices, market pricing error and model blends by hour once [market data](data/market/README.md) is collected. See [MARKET.md](MARKET.md).
- [test_study.py](test_study.py) checks calendar coverage, input isolation, saved benchmarks and sensitivity to future labels and held-out covariates.

### Model details

The Gaussian identity-link GAM uses cubic B-splines on a standardized grid with unit spacing. We penalize second differences of spline coefficients with weight 10 and their squared magnitudes with weight 1. Calendar sine and cosine and binary indicators enter linearly with ridge penalty 30. The intercept is unpenalized. Ridge uses penalty 30 on all slopes. The tree model uses 100 boosting steps, up to five leaves, at least 30 observations per leaf, learning rate 0.05 and L2 penalty 10. All hyperparameters are fixed. Each training fold supplies the median imputations, means and standard deviations. Inputs are clipped at four standard deviations.

The primary metric is mean squared error for estimating the conditional mean. The plots and tables also report root mean squared error and mean absolute error in °F. Signed error equals observed minus forecast. Intervals use 10,000 paired resamples of nonoverlapping 14-day blocks, including the last partial block. They describe the realized forecasts and exclude uncertainty from refitting, multiple comparisons and model selection.

### Scope

The historical replay uses archived observation timestamps and forecast issue cycles. Actual receipt times remain unverified. The IEM high is a proxy for the weather outcome used by an exchange. Forecast and settlement windows can differ. Kalshi's SFO contract settled on the NWS climate report until August 13, 2026 and on The Weather Company's reported value from August 14. No 2026 observations, exchange prices or trading performance enter the analysis.
