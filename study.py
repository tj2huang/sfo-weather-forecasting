"""Expanding monthly fits, additive effects, and paired comparison of forecast errors."""
import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from scipy.linalg import block_diag
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from features import BASE, GROUPS, LINEAR, ROOT, build

OUT = ROOT/'results'
SPECS = {'base':BASE, **{k:BASE+v for k,v in GROUPS.items()},'all':BASE+sum(GROUPS.values(),[])}
START = pd.Timestamp('2023-01-01')
GAP = pd.Timedelta(days=2)

def basis(z, name):
    if name in LINEAR:
        return z[:,None], np.array([[30.]])
    # Cubic P-splines. Regular knots extend past both ends of the domain.
    b = BSpline.design_matrix(z.clip(-4,4),np.arange(-7,8),3).toarray()
    ident = np.eye(b.shape[1])
    d = np.diff(ident,n=2,axis=0)
    return b, 10*d.T@d+ident

def standardize(train, test, cols):
    a = train[cols].to_numpy(float)
    med = np.nanmedian(a,axis=0)
    a = np.where(np.isnan(a),med,a)
    mu,sd = a.mean(0),a.std(0).clip(min=1e-6)
    def transform(z):
        return ((np.where(np.isnan(z),med,z)-mu)/sd).clip(-4,4)
    return transform(a),transform(test[cols].to_numpy(float)),mu,sd

def fit(train, test, cols, method, curves=None):
    """Correct NBM guidance. All fitted transformations use the training fold only."""
    a,b,mu,sd = standardize(train,test,cols)
    y = (train.target_high_f-train.nbs_forecast_f).to_numpy()
    ref = test.nbs_forecast_f.to_numpy()
    if method=='trees':
        model = HistGradientBoostingRegressor(max_iter=100,learning_rate=.05,
            max_leaf_nodes=5,min_samples_leaf=30,l2_regularization=10,
            early_stopping=False,random_state=92)
        return ref+model.fit(a,y).predict(b)
    if method=='ridge':
        A = np.column_stack([np.ones(len(a)),a])
        B = np.column_stack([np.ones(len(b)),b])
        penalty = np.diag([0.]+[30.]*len(cols))
    elif method=='gam':
        terms = [basis(z,k) for z,k in zip(np.vstack([a,b]).T,cols)]
        design = np.column_stack([np.ones(len(a)+len(b))]+[t[0] for t in terms])
        A,B = design[:len(a)],design[len(a):]
        penalty = block_diag([[0.]],*[t[1] for t in terms])
    else:
        raise ValueError(method)
    coef = np.linalg.solve(A.T@A+penalty,A.T@y)
    if curves is not None and method=='gam':
        pos = 1
        for j,(name,(mat,_)) in enumerate(zip(cols,terms)):
            size = mat.shape[1]
            if name not in LINEAR:
                grid = np.linspace(*train[name].quantile([.02,.98]),81)
                raw = basis((grid-mu[j])/sd[j],name)[0]
                effect = (raw-mat[:len(a)].mean(0))@coef[pos:pos+size]
                curves.append(pd.DataFrame(dict(month=test.date.min(),feature=name,
                                                 value=grid,effect_f=effect)))
            pos += size
    return ref+B@coef

def walk(x, methods=('ridge','gam','trees'), specs=SPECS):
    """Fixed design, no lagged outcomes. Return a forecast for each scored date."""
    curves,blocks = [],[]
    with threadpool_limits(limits=1):
        for start in pd.date_range(START,x.date.max(),freq='MS'):
            tr = x[x.date<=start-GAP]
            te = x[(x.date>=start)&(x.date<start+pd.offsets.MonthBegin())]
            out = te[['date','target_high_f','nbs_forecast_f']].copy()
            out['last_label'] = tr.date.max()
            for key,cols in specs.items():
                for m in methods:
                    out[m+'_'+key] = fit(tr,te,cols,m,curves if key=='base' else None)
            blocks.append(out)
    return pd.concat(blocks,ignore_index=True),pd.concat(curves,ignore_index=True) if curves else None

def summary(p):
    methods = list(p.columns[4:])
    e = p[methods].rsub(p.target_high_f,axis=0)
    rows = pd.DataFrame({'rmse':np.sqrt((e**2).mean()),'mae':e.abs().mean(),'bias':e.mean()})
    for yr,g in e.groupby(p.date.dt.year):
        rows[str(yr)] = np.sqrt((g**2).mean())
    rows.index.name = 'model'
    return rows

def contrasts(p,block=14):
    pairs = [('gam_base','ridge_base'),('gam_base','trees_base')]
    pairs += [(m+'_'+k,m+'_base') for m in ['gam','ridge','trees'] for k in SPECS if k!='base']
    return paired_intervals({(m,b):(p.target_high_f-p[m])**2-(p.target_high_f-p[b])**2
                             for m,b in pairs},block)

def paired_intervals(differences,block=14):
    """Mean loss differences for aligned dates, resampled in calendar blocks."""
    size = len(next(iter(differences.values())))
    idx = np.arange(size)//block
    n = idx.max()+1
    weights = np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=10000)
    counts = weights@np.bincount(idx)
    rows = []
    for (m,b),d in differences.items():
        boot = weights@pd.Series(d).groupby(idx).sum().values/counts
        rows.append([m,b,d.mean(),*np.quantile(boot,[.025,.975])])
    return pd.DataFrame(rows,columns=['model','reference','delta_mse','lo','hi'])

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    x = build()
    x[BASE+sum(GROUPS.values(),[])].isna().sum().rename('missing').to_csv(OUT/'missing.csv')
    p,curves = walk(x)
    p.to_csv(OUT/'predictions.csv',index=False)
    curves.to_csv(OUT/'curves.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    s = summary(p)
    s.to_csv(OUT/'scores.csv')
    c = contrasts(p)
    c.to_csv(OUT/'contrasts.csv',index=False)
    print(s.round(4).to_string())
    print(c.round(4).to_string(index=False))
