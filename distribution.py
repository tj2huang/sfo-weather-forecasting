"""Lab 06. Forecast the spread of future SFO errors and compute integer temperature probabilities."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr, stdtr

import mean
from study import START, GAP, OUT, paired_intervals, standardize

SPREAD = ['nbm_xnd_f','nbs_forecast_f','nbm_anomaly_f','remaining_warming_f',
          'disagreement_f','sfo_wind_kt','regional_wind_kt',
          'gfs_revision_std_24h_f','nbs_revision_std_24h_f']
# Inclusive upper endpoints relative to that morning's NBM. Research ladder only.
GRID = np.arange(-50,181)
OFFSETS = np.array([-5,-3,-1,1,3])


def scale_fit(train, test, cols):
    """Ridge-regularized Gaussian log variance on walk-forward squared errors."""
    e2 = train.error2.to_numpy()
    if not cols:
        return np.full(len(test), np.sqrt(e2.mean()))
    a,b,*_ = standardize(train,test,cols)
    design = np.column_stack([np.ones(len(a)),a])
    def objective(beta):
        log_v = design @ beta
        ratio = e2*np.exp(-log_v)
        penalty = 100*beta
        penalty[0] = 0
        loss = .5*((log_v+ratio).sum() + penalty@beta)
        grad = .5*(design.T @ (1-ratio)) + penalty
        return loss,grad
    init = np.r_[np.log(e2.mean()),np.zeros(len(cols))]
    res = minimize(objective,init,jac=True,method='L-BFGS-B')
    if not res.success:
        raise RuntimeError(res.message)
    return np.exp(.5*(res.x[0]+b @ res.x[1:]))


def scales(x, p):
    """p includes out-of-sample mean forecasts from July 2021, including warm-up."""
    data = x.loc[p.index].copy()
    if not data.date.equals(p.date):
        raise ValueError('Mean forecasts and weather dates differ')
    data['error2'] = (data.target_high_f-p.kernel)**2
    data['regional_wind_kt'] = data[['oak_wind_kt','lvk_wind_kt','sjc_wind_kt','sac_wind_kt']].mean(axis=1)
    blocks = []
    for month in pd.date_range(START,data.date.max(),freq='MS'):
        train = data[data.date<=month-GAP]
        test = data[(data.date>=month)&(data.date<month+pd.offsets.MonthBegin())]
        out = test[['date','target_high_f','nbs_forecast_f','morning_high_f']].copy()
        out['last_label'] = train.date.max()
        out['location_f'] = p.kernel.loc[test.index]
        for key,cols in [('constant',[]),('xnd',['nbm_xnd_f']),('weather',SPREAD)]:
            # Errors already include rounding. Remove the approximate variance
            # of unit quantization before integrating a continuous CDF.
            variance = scale_fit(train,test,cols)**2
            out[key+'_sd_f'] = np.sqrt(np.maximum(variance-1/12, .25))
        blocks.append(out)
    return pd.concat(blocks,ignore_index=True)


def probabilities(upper, mu, sd, floor=-np.inf, family='normal'):
    """Mass for inclusive integer upper bounds followed by one open right tail.

    For a batch, pass vectors of parameters and either shared cuts or a matrix
    of cuts (days x boundaries). Censor rounded outcomes at the morning high.
    sd is the latent standard deviation before rounding and censoring.
    """
    upper = np.asarray(upper,float)
    if (upper.ndim == 0 or not upper.shape[-1] or not np.isfinite(upper).all()
            or (np.rint(upper)!=upper).any() or (np.diff(upper)<=0).any()):
        raise ValueError('Expected strictly increasing integer upper bounds')
    mu,sd,floor = np.broadcast_arrays(mu,sd,floor)
    if not np.isfinite(mu).all() or not np.isfinite(sd).all() or (sd<=0).any():
        raise ValueError('Expected finite locations and positive finite scales')
    if np.isnan(floor).any() or np.isposinf(floor).any():
        raise ValueError('Missing floor. Use -np.inf to disable censoring.')
    z = (upper+.5-mu[...,None])/sd[...,None]
    z = np.where(upper < np.rint(floor[...,None]), -np.inf, z)
    if family == 'normal':
        cdf = ndtr
    elif family == 't8':
        def cdf(q):
            return stdtr(8,q*np.sqrt(8/6))
    else:
        raise ValueError(family)
    # Subtract survival probabilities on the right to preserve small tail masses.
    lo = np.concatenate([np.full_like(z[...,:1],-np.inf),z],axis=-1)
    hi = np.concatenate([z,np.full_like(z[...,:1],np.inf)],axis=-1)
    return np.where(lo>0,cdf(-lo)-cdf(-hi),cdf(hi)-cdf(lo))


def forecast(data, scale='weather', family='normal'):
    args = (data.location_f.to_numpy(),data[scale+'_sd_f'].to_numpy(),
            data.morning_high_f.to_numpy(),family)
    cuts = data.nbs_forecast_f.to_numpy()[:,None]+OFFSETS
    return probabilities(GRID[:-1],*args), probabilities(cuts,*args)


def evaluate(data, scale, family='normal'):
    y = np.rint(data.target_high_f.to_numpy()).astype(int)
    grid = GRID
    # Integer CRPS = sum of squared CDF errors over unit-spaced cut points.
    if y.min()<=grid[0] or y.max()>=grid[-1]:
        raise ValueError('Expand scoring grid')
    pmf,bins = forecast(data,scale,family)
    cdf = pmf.cumsum(axis=1)[:,:-1]
    crps = ((cdf-(grid[:-1]>=y[:,None]))**2).sum(axis=1)
    mass = pmf[np.arange(len(y)),y-grid[0]]
    cuts = data.nbs_forecast_f.to_numpy()[:,None]+OFFSETS
    win = (y[:,None]>cuts).sum(axis=1)
    truth = np.eye(bins.shape[1])[win]
    losses = pd.DataFrame({'crps':crps,'integer_nll':-np.log(mass),
                           'brier':((bins-truth)**2).sum(axis=1),
                           'bin_nll':-np.log(bins[np.arange(len(y)),win])})
    return losses,bins,truth


def daily(data):
    """Summarize the selected distribution without using realized highs."""
    pmf,bins = forecast(data)
    result = data.copy()
    result['expected_high_f'] = pmf @ GRID
    result['sd_f'] = np.sqrt(pmf @ (GRID**2)-result.expected_high_f**2)
    cdf = pmf.cumsum(axis=1)
    for pct in (5,50,95):
        result[f'q{pct:02d}_f'] = GRID[(cdf>=pct/100).argmax(axis=1)]
    inside = (GRID>=result.q05_f.to_numpy()[:,None]) & (GRID<=result.q95_f.to_numpy()[:,None])
    result['interval_mass'] = (pmf*inside).sum(axis=1)
    for j,offset in enumerate(OFFSETS,1):
        result[f'upper_{j}'] = result.nbs_forecast_f+offset
    for j,col in enumerate(bins.T,1):
        result[f'p{j}'] = col
    return result


def diagnostics(result):
    """Group days by predicted spread for reporting after the replay."""
    y = np.rint(result.target_high_f)
    rows = []
    for group,g in result.groupby(pd.qcut(result.sd_f,5,labels=False)):
        obs = y.loc[g.index]
        rows.append(dict(quintile=group+1, days=len(g),
                         predicted_rms_sd=np.sqrt((g.sd_f**2).mean()),
                         rmse=np.sqrt(((obs-g.expected_high_f)**2).mean()),
                         mean_error=(obs-g.expected_high_f).mean(),
                         interval_mass=g.interval_mass.mean(),
                         coverage=obs.between(g.q05_f,g.q95_f).mean()))
    return pd.DataFrame(rows)


def report(data):
    losses,rows = {},[]
    for name,scale,family in [('constant','constant','normal'),('xnd','xnd','normal'),
                              ('weather','weather','normal'),('weather_t8','weather','t8')]:
        loss,bins,truth = evaluate(data,scale,family)
        losses[name] = loss
        for year,subset in [('all',loss),*loss.groupby(data.date.dt.year)]:
            i = subset.index
            top = bins[i].argmax(axis=1)
            rows.append(dict(model=name,period=year,days=len(subset),**subset.mean(),
                             favorite_probability=bins[i,top].mean(),
                             favorite_hit=truth[i,top].mean()))
    scores = pd.DataFrame(rows)
    pairs = [('weather','constant'),('weather','xnd'),('weather_t8','weather')]
    intervals = []
    for metric in losses['constant']:
        delta = {(m,b):losses[m][metric]-losses[b][metric] for m,b in pairs}
        ci = paired_intervals(delta).rename(columns={'delta_mse':'difference'})
        intervals.append(ci.assign(metric=metric))
    intervals = pd.concat(intervals,ignore_index=True)
    scores.to_csv(OUT/'distribution_scores.csv',index=False)
    intervals.to_csv(OUT/'distribution_contrasts.csv',index=False)
    result = daily(data)
    result.to_csv(OUT/'distribution_predictions.csv',index=False)
    diagnostics(result).to_csv(OUT/'spread_calibration.csv',index=False)
    print(scores.round(5).to_string(index=False))
    print(intervals.round(5))


if __name__ == '__main__':
    x = mean.build(extended=True)
    report(scales(x,mean.walk(x,comparisons=False)))
