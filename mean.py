"""Lab 06. Monthly SFO high forecasts, including a prequential scale-training history."""
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from features import BASE, GROUPS, build
from lag import adjust
from study import GAP, OUT, START, fit, paired_intervals, standardize, summary

WARMUP = pd.Timestamp('2021-07-01')
INLAND = BASE + GROUPS['inland']
CHANGES = ['nbm_change_f','temp_anomaly_f','nbm_anomaly_f','warming_change_f','dew_anomaly_f']
WINDS = ['sac_wind_kt','sjc_wind_kt','sfo_north_kt','sjc_westerly_kt',
         'sac_westerly_kt','oak_wind_kt','lvk_wind_kt']
WEATHER = INLAND + GROUPS['warming'] + CHANGES + WINDS
HISTORY = ['error_lag2_f','change_since_high_f','recent_bias_f','warming_lag2_f']
FULL = WEATHER + HISTORY


def with_history(x):
    """Daily input history may update within a test month. Fitted parameters may not."""
    if not pd.DatetimeIndex(x.date).equals(pd.date_range(x.date.min(), x.date.max())):
        raise ValueError('Expected one ordered row per calendar day')
    prior = x.target_high_f.shift(2)
    error = prior - x.nbs_forecast_f.shift(2)
    return x.assign(error_lag2_f=error, change_since_high_f=x.nbs_forecast_f-prior,
                    recent_bias_f=error.rolling(7).mean(),
                    warming_lag2_f=error+x.remaining_warming_f.shift(2))


def kernel_fit(train, test, cols=FULL, pressure=True, seasonal=False):
    """Kernel ridge on the NBM residual. Test rows only interact with training rows."""
    a,b,*_ = standardize(train,test,cols)
    y = (train.target_high_f-train.nbs_forecast_f).to_numpy()
    def kernel(z):
        distance = cdist(z,a,'sqeuclidean') / len(cols)
        k = 10 + .1*(z @ a.T) + 3*np.exp(-.5*distance)
        if pressure:
            j = cols.index('pressure_gap_hpa')
            similar = np.exp(-.5*(z[:,j,None]-a[:,j])**2)
            if seasonal:
                phase = [cols.index('sin_year'), cols.index('cos_year')]
                similar *= 1 + .2*(z[:,phase] @ a[:,phase].T)
            k += similar
        return k
    gram = kernel(a)
    gram.flat[::len(a)+1] += 4
    weights = solve(gram, y, assume_a='pos')
    return test.nbs_forecast_f.to_numpy() + kernel(b) @ weights


def walk(x, comparisons=True):
    """Generate the selected mean from July 2021 and comparisons from January 2023."""
    x = with_history(x)
    forecasts = []
    with threadpool_limits(limits=1):
        for month in pd.date_range(WARMUP,x.date.max(),freq='MS'):
            train = x[x.date <= month-GAP]
            test = x[(x.date >= month) & (x.date < month+pd.offsets.MonthBegin())]
            p = test[['date','target_high_f','nbs_forecast_f']].copy()
            p['last_label'] = train.date.max()
            p['kernel'] = kernel_fit(train,test)
            if comparisons:
                p['trees'] = fit(train,test,BASE,'trees')
                p['gam'] = fit(train,test,BASE,'gam')
                p['gam_inland'] = fit(train,test,INLAND,'gam')
                if month >= START:
                    p['weather_only'] = kernel_fit(train,test,WEATHER)
                    p['generic'] = kernel_fit(train,test,pressure=False)
                    p['seasonal'] = kernel_fit(train,test,seasonal=True)
                    p['kernel_base'] = kernel_fit(train,test,BASE)
            forecasts.append(p)
    p = pd.concat(forecasts)
    if comparisons:
        for name in ('trees','gam','gam_inland'):
            corrected = adjust(x,p[name].reindex(x.index))
            p[name+'_lag2'] = corrected
    return p


def report(p):
    data = p.loc[p.date>=START].copy()
    scores = summary(data)
    pairs = [('gam_inland_lag2','gam_lag2'),('kernel','trees_lag2'),
             ('weather_only','trees_lag2'),('kernel','weather_only'),
             ('weather_only','kernel_base'),('kernel','generic'),('seasonal','kernel')]
    losses = data.iloc[:,4:].rsub(data.target_high_f,axis=0)**2
    intervals = paired_intervals({(m,b):losses[m]-losses[b] for m,b in pairs})
    scores.to_csv(OUT/'mean_scores.csv')
    intervals.to_csv(OUT/'mean_contrasts.csv',index=False)
    data.to_csv(OUT/'mean_predictions.csv',index=False)
    print(scores.round(4))
    print(intervals.round(4))


if __name__ == '__main__':
    report(walk(build(extended=True)))
