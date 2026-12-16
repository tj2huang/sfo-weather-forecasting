"""Secondary comparison to the previous two-day correction on the original inputs."""
import numpy as np
import pandas as pd
from study import OUT, START, GAP, BASE, build, fit, summary
from threadpoolctl import threadpool_limits

def adjust(x,f):
    """Fit the lag slope on earlier pairs of unadjusted walk-forward errors."""
    e = x.target_high_f-f
    lag = e.shift(2)
    corrected = f.copy()
    for month in pd.date_range(START,x.date.max(),freq='MS'):
        use = (x.date<=month-GAP)&e.notna()&lag.notna()
        beta = (lag[use]@e[use])/(lag[use]@lag[use])
        idx = (x.date>=month)&(x.date<month+pd.offsets.MonthBegin())
        corrected.loc[idx] += beta*lag[idx]
    return corrected

def run(x,p):
    score = p[['date','target_high_f','nbs_forecast_f','last_label']].copy()
    with threadpool_limits(limits=1):
        for method in ['ridge','gam','trees']:
            # Generate out-of-sample warm-up predictions for training the lag slope.
            f = pd.Series(index=x.index,dtype=float)
            for month in pd.date_range('2021-07-01',START,freq='MS',inclusive='left'):
                te = x[(x.date>=month)&(x.date<month+pd.offsets.MonthBegin())]
                f.loc[te.index] = fit(x[x.date<=month-GAP],te,BASE,method)
            f.loc[x.date>=START] = p[method+'_base'].to_numpy()
            corrected = adjust(x,f)
            score[method+'_lag2'] = corrected[x.date>=START].to_numpy()
    return score

if __name__=='__main__':
    p = pd.read_csv(OUT/'predictions.csv',parse_dates=['date'])
    q = run(build(),p)
    q.to_csv(OUT/'lag_predictions.csv',index=False)
    s = summary(q)
    s.to_csv(OUT/'lag_scores.csv')
    print(s.round(4))
