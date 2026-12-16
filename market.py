"""Market-implied distributions, market pricing error, model blends and trading scores.

Inputs follow data/market/README.md: hourly top-of-book quotes for every bin of
KXHIGHTSFO and one settlement row per event. Every snapshot is scored at the
hour it was quoted. Fitted parameters only use events that settled before the
first snapshot they are applied to. Daily history features update as soon as
each earlier event settles.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr

from distribution import probabilities
from study import OUT, ROOT, paired_intervals, standardize

TZ = 'America/Los_Angeles'
DATA = ROOT/'data/market'
SWITCH = pd.Timestamp('2026-08-14')   # first event settled by The Weather Company, not the NWS report
REFERENCE_HOUR = 9                    # each day's pricing error uses its 9 a.m. Pacific market
HISTORY_DAYS = 7
WARMUP_DAYS = 60                      # settled training days per hour before the first fit
POOL_PENALTY = 10.                    # shrinks the pool toward the market price
RIDGE_PENALTY = 30.
EPS = 1e-3                            # probability floor before pooling and scoring
TICK_FLOOR = .005                     # midpoint of a bin bid at 0 and offered at 1 cent
FEE_RATE = .07                        # quadratic taker fee per order, rounded up to a cent. Verify.
CONTRACTS = 10                        # order size used to round fees
THRESHOLD = .03                       # minimum expected value per contract after fees
QUOTES = ['date','ts_utc','ticker','strike_type','floor_strike','cap_strike','yes_bid','yes_ask']
SETTLEMENTS = ['date','settled_f','settled_ts_utc']
HISTORY = ['market_error_last_f','market_error_age_d','market_bias_7d_f','market_nll_7d']
BIAS = ['market_error_last_f','market_bias_7d_f']
SOURCES = ['market','market_normal','debiased','corrected','model','pool']
PRICES = [0,.02,.05,.1,.2,.35,.5,.65,.8,.9,.95,.98,1]


def bounds(strike_type, floor_strike, cap_strike):
    """Inclusive integer bounds from Kalshi strike fields. Open ends are infinite.

    'less' with cap 55 is '54° or below'. 'greater' with floor 62 is '63° or above'.
    'between' with floor 57 and cap 58 is '57° to 58°'.
    """
    kind = np.asarray(strike_type, dtype=object)
    lo, hi = np.asarray(floor_strike, float), np.asarray(cap_strike, float)
    if not np.isin(kind, ['less','between','greater']).all():
        raise ValueError('Unknown strike type')
    lower = np.select([kind=='less', kind=='greater'], [-np.inf, lo+1], lo)
    upper = np.select([kind=='greater', kind=='less'], [np.inf, hi-1], hi)
    finite = np.r_[lower[np.isfinite(lower)], upper[np.isfinite(upper)]]
    if (np.isnan(lower).any() or np.isnan(upper).any() or (np.rint(finite)!=finite).any()
            or (lower>upper).any()):
        raise ValueError('Expected integer strikes')
    return lower, upper


def fill_hours(quotes, freq='h'):
    """Carry each bin's last quote forward to every snapshot time of its event.

    Hourly candles are absent for some bins in some hours. A filled row repeats
    the previous bid and ask, sets volume to zero and is marked filled. Hours
    before a bin's first candle stay absent, so ladder() drops those snapshots.
    """
    q = quotes.copy()
    q['ts_utc'] = pd.to_datetime(q.ts_utc, utc=True)
    q['filled'] = q.filled.astype(bool) if 'filled' in q else False
    span = q.groupby('date').ts_utc.agg(['min','max'])
    keep = [c for c in q.columns if c not in ('ts_utc','volume')]
    out = []
    for (date, _), g in q.groupby(['date','ticker'], sort=False):
        times = pd.date_range(*span.loc[date], freq=freq, name='ts_utc')
        g = g.set_index('ts_utc').reindex(times)
        new = g.ticker.isna()
        g[keep] = g[keep].ffill()
        if 'volume' in g:
            g['volume'] = g.volume.fillna(0.)
        g['filled'] = g.filled.astype(bool) | new
        out.append(g[g.ticker.notna()].reset_index())
    return pd.concat(out, ignore_index=True)[list(dict.fromkeys([*quotes.columns, 'filled']))]


def load(quotes=DATA/'quotes.csv.gz', settlements=DATA/'settlements.csv'):
    return fill_hours(pd.read_csv(quotes)), pd.read_csv(settlements)


def ladder(quotes, settlements):
    """One row per bin and snapshot: bounds, quotes, implied probability and outcome.

    The implied probability is the bid-ask midpoint normalized across the ladder.
    A missing bid counts as 0 and a missing ask as 1. Snapshots with a gap in
    the ladder, a crossed quote or a bin with no quote on either side are
    dropped and counted in attrs['dropped'].
    """
    for frame, cols in [(quotes, QUOTES), (settlements, SETTLEMENTS)]:
        missing = sorted(set(cols)-set(frame.columns))
        if missing:
            raise ValueError(f'Missing columns: {missing}')
    q = quotes.copy()
    q['date'] = pd.to_datetime(q.date)
    q['ts_utc'] = pd.to_datetime(q.ts_utc, utc=True)
    q['yes_bid'], q['yes_ask'] = q.yes_bid.astype(float), q.yes_ask.astype(float)
    q['lower'], q['upper'] = bounds(q.strike_type, q.floor_strike, q.cap_strike)
    q = q.sort_values(['date','ts_utc','lower'], kind='stable', ignore_index=True)
    if q.duplicated(['date','ts_utc','lower']).any():
        raise ValueError('Duplicate bins in a snapshot')
    if not (q.yes_bid.dropna().between(0,1).all() and q.yes_ask.dropna().between(0,1).all()):
        raise ValueError('Quotes must be in dollars between 0 and 1')
    key = q.groupby(['date','ts_utc'], sort=False).ngroup()
    prev = q.upper.groupby(key).shift()
    ok = pd.Series(np.where(prev.isna(), q.lower.eq(-np.inf), q.lower.eq(prev+1)))
    ok &= (q.yes_bid.notna() | q.yes_ask.notna()) & ~(q.yes_bid > q.yes_ask)
    ok = ok.groupby(key).transform('all') & q.upper.groupby(key).transform('last').eq(np.inf)
    dropped = key[~ok].nunique()
    q = q[ok].reset_index(drop=True)
    q['snap'] = q.groupby(['date','ts_utc'], sort=False).ngroup()
    q['k'] = q.groupby('snap').snap.transform('size')
    q['mid'] = (q.yes_bid.fillna(0)+q.yes_ask.fillna(1))/2
    q['p_market'] = q.mid/q.mid.groupby(q.snap).transform('sum')

    s = settlements[SETTLEMENTS].copy()
    s['date'] = pd.to_datetime(s.date)
    s['settled_ts_utc'] = pd.to_datetime(s.settled_ts_utc, utc=True)
    if s.date.duplicated().any():
        raise ValueError('Expected one settlement per event date')
    q = q.merge(s, on='date', how='left', validate='many_to_one')
    q['regime'] = np.where(q.date>=SWITCH, 'TWC', 'NWS')
    settled = np.rint(q.settled_f.astype(float))
    q['outcome'] = (q.lower.le(settled) & q.upper.ge(settled)).astype(float).where(settled.notna())
    if not q.outcome.groupby(q.snap).sum().where(settled.groupby(q.snap).first().notna(), 1).eq(1).all():
        raise ValueError('Settlement value outside the ladder')
    # Local clock hours from the event date's midnight, so 9 a.m. is 9 on DST days too.
    local = q.ts_utc.dt.tz_convert(TZ).dt.tz_localize(None)
    q['hour'] = ((local-q.date).dt.total_seconds()/3600).round(2)
    q.attrs['dropped'] = int(dropped)
    return q


def normal_fit(upper, p, floor=TICK_FLOOR):
    """One discretized Gaussian per row, minimizing cross-entropy to p.

    upper holds inclusive integer upper bounds (rows x bins-1), p bin probabilities
    (rows x bins). Boundaries sit half a degree above each upper bound, as in
    distribution.probabilities. Each bin also gets a constant floor of probability,
    because a bin bid at 0 and offered at 1 cent still has a 0.5 cent midpoint:
    fitted q = (1 - bins*floor)*Gaussian + floor. Means stay within 3°F of the
    ladder's outer edges, where a ladder with almost all mass in a tail leaves
    them weakly identified.
    """
    upper, p = np.asarray(upper, float), np.asarray(p, float)
    n, k = p.shape
    edge = np.column_stack([np.full(n,-np.inf), upper+.5, np.full(n,np.inf)])
    centers = np.column_stack([upper[:,0]-1, (upper[:,:-1]+1+upper[:,1:])/2, upper[:,-1]+2])
    mu0 = (p*centers).sum(1)
    sd0 = np.sqrt((p*(centers-mu0[:,None])**2).sum(1)).clip(.5, 6)
    scale = 1-k*floor

    def loss(theta):
        mu, sd = theta[:n], np.exp(theta[n:])
        z = (edge-mu[:,None])/sd[:,None]
        finite = np.isfinite(z)
        zf = np.where(finite, z, 0)
        phi = np.exp(-.5*zf**2)/np.sqrt(2*np.pi)*finite
        q = scale*np.clip(np.diff(ndtr(z), axis=1), 0, None)+floor
        q = np.clip(q, 1e-15, None)
        w = scale*p/q
        grad = np.r_[(w*np.diff(phi, axis=1)).sum(1)/sd, (w*np.diff(zf*phi, axis=1)).sum(1)]
        return -(p*np.log(q)).sum(), grad

    span = [(lo-3, hi+3) for lo, hi in zip(upper[:,0], upper[:,-1])]
    res = minimize(loss, np.r_[mu0.clip(upper[:,0]-3, upper[:,-1]+3), np.log(sd0)], jac=True,
                   method='L-BFGS-B', bounds=span+[(np.log(.3), np.log(8))]*n,
                   options=dict(maxiter=20000, ftol=1e-13, gtol=1e-9))
    return res.x[:n], np.exp(res.x[n:])


def ladder_probabilities(lad, mu, sd, floor=None):
    """Gaussian probabilities on each snapshot's own ladder. Parameters are per snapshot."""
    mu, sd = np.asarray(mu, float), np.asarray(sd, float)
    floor = np.full(len(mu), -np.inf) if floor is None else np.nan_to_num(
        np.asarray(floor, float), nan=-np.inf, neginf=-np.inf)
    out = np.full(len(lad), np.nan)
    for k, rows in lad.groupby('k', sort=False):
        ids = rows.snap.to_numpy()[::k]
        ok = np.isfinite(mu[ids]) & np.isfinite(sd[ids])
        p = np.full((len(ids), k), np.nan)
        if ok.any():
            upper = rows.upper.to_numpy().reshape(-1, k)[:, :-1]
            p[ok] = probabilities(upper[ok], mu[ids][ok], sd[ids][ok], floor[ids][ok])
        out[rows.index.to_numpy()] = p.ravel()
    return out


def snapshot_scores(lad, col):
    """Log loss and Brier score per snapshot after flooring probabilities at EPS."""
    p = lad[col].clip(lower=EPS)
    p = p/p.groupby(lad.snap).transform('sum')
    nll = -np.log(p.where(lad.outcome.eq(1))).groupby(lad.snap).sum(min_count=1)
    brier = ((p-lad.outcome)**2).groupby(lad.snap).sum(min_count=1)
    return nll.to_numpy(), brier.to_numpy()


def implied(lad):
    """One row per snapshot: fitted market mean and spread in °F, book costs and scores."""
    g = lad.groupby('snap', sort=True)
    snap = g[['date','ts_utc','hour','regime','settled_f','settled_ts_utc']].first()
    snap['overround'] = lad.yes_ask.fillna(1).groupby(lad.snap).sum()-1
    snap['spread'] = (lad.yes_ask.fillna(1)-lad.yes_bid.fillna(0)).groupby(lad.snap).mean()
    mu, sd = np.full(len(snap), np.nan), np.full(len(snap), np.nan)
    for k, rows in lad.groupby('k', sort=False):
        ids = rows.snap.to_numpy()[::k]
        mu[ids], sd[ids] = normal_fit(rows.upper.to_numpy().reshape(-1,k)[:,:-1],
                                      rows.p_market.to_numpy().reshape(-1,k))
    snap['market_mu_f'], snap['market_sd_f'] = mu, sd
    snap['nll_market'], snap['brier_market'] = snapshot_scores(lad, 'p_market')
    return snap.reset_index(drop=True)


def pricing_errors(snap):
    """Settled value minus the market's fitted mean at REFERENCE_HOUR, one row per day."""
    ref = snap[snap.hour.eq(REFERENCE_HOUR) & snap.settled_f.notna()]
    return pd.DataFrame({'date':ref.date, 'settled_ts_utc':ref.settled_ts_utc,
                         'market_error_f':ref.settled_f-ref.market_mu_f,
                         'market_nll':ref.nll_market}).reset_index(drop=True)


def history(snap, errors, days=HISTORY_DAYS):
    """Market pricing errors known at each snapshot: earlier days settled before its timestamp."""
    e = errors.dropna().sort_values('date', ignore_index=True)
    if e.empty:
        return pd.DataFrame(np.nan, index=snap.index, columns=HISTORY)
    ts = snap.ts_utc.dt.tz_convert(None).to_numpy()
    known = ((e.settled_ts_utc.dt.tz_convert(None).to_numpy()[None,:] < ts[:,None])
             & (e.date.to_numpy()[None,:] < snap.date.to_numpy()[:,None]))
    rank = np.cumsum(known[:,::-1], axis=1)[:,::-1]
    window = known & (rank<=days)
    n, has = window.sum(1), known.any(1)
    last = (known & (rank==1)).argmax(1)
    err, nll = e.market_error_f.to_numpy(), e.market_nll.to_numpy()
    age = (snap.date.to_numpy()-e.date.to_numpy()[last])/np.timedelta64(1,'D')
    with np.errstate(invalid='ignore', divide='ignore'):
        return pd.DataFrame({
            'market_error_last_f': np.where(has, err[last], np.nan),
            'market_error_age_d': np.where(has, age, np.nan),
            'market_bias_7d_f': np.where(n>0, (window*err).sum(1)/n, np.nan),
            'market_nll_7d': np.where(n>0, (window*nll).sum(1)/n, np.nan)}, index=snap.index)


def lab06(path=OUT/'distribution_predictions.csv'):
    """Lab 06 daily forecasts as model input, issued at 9 a.m. Pacific."""
    p = pd.read_csv(path, parse_dates=['date'])
    ts = (p.date+pd.Timedelta(hours=9)).dt.tz_localize(TZ).dt.tz_convert('UTC')
    return pd.DataFrame(dict(date=p.date, ts_utc=ts, location_f=p.location_f,
                             sd_f=p.weather_sd_f, floor_f=p.morning_high_f))


def attach_model(lad, snap, model):
    """Model bin probabilities at the snapshots each forecast was issued for."""
    m = model.copy()
    m['date'] = pd.to_datetime(m.date)
    m['ts_utc'] = pd.to_datetime(m.ts_utc, utc=True)
    if m.duplicated(['date','ts_utc']).any():
        raise ValueError('Expected one model forecast per date and time')
    if 'floor_f' not in m:
        m['floor_f'] = np.nan
    s = snap[['date','ts_utc']].merge(m, on=['date','ts_utc'], how='left', validate='one_to_one')
    lad['p_model'] = ladder_probabilities(lad, s.location_f, s.sd_f, s.floor_f)
    snap['model_mu_f'] = s.location_f.to_numpy()
    snap['model_minus_market_f'] = snap.model_mu_f-snap.market_mu_f


def walk(frame, fit, need=None, warmup=WARMUP_DAYS):
    """Refit monthly for each snapshot hour on events settled before the month's first snapshot.

    frame has one row per snapshot or per bin. fit(train, test) returns values
    aligned with test and a dict of fitted parameters.
    """
    values, info = np.full(len(frame), np.nan), []
    usable = frame.settled_f.notna() & (frame[need].notna() if need else True)
    for month, test in frame.groupby(frame.date.dt.to_period('M')):
        if need:
            test = test[test[need].notna()]
        if test.empty:
            continue
        known = usable & frame.settled_ts_utc.lt(test.ts_utc.min())
        for hour, t in test.groupby('hour'):
            train = frame[known & frame.hour.eq(hour)]
            if train.date.nunique() < warmup:
                continue
            values[t.index.to_numpy()], params = fit(train, t)
            info.append(dict(month=str(month), hour=hour, days=train.date.nunique(), **params))
    return values, pd.DataFrame(info)


def debias(cols, penalty=RIDGE_PENALTY):
    """Ridge model for the settled value minus the market's fitted mean."""
    def fit(train, test):
        use = [c for c in cols if train[c].notna().any()]
        y = (train.settled_f-train.market_mu_f).to_numpy()
        if use:
            a, b = standardize(train, test, use)[:2]
        else:
            a, b = np.empty((len(train),0)), np.empty((len(test),0))
        A, B = (np.column_stack([np.ones(len(z)), z]) for z in (a, b))
        coef = np.linalg.solve(A.T@A+np.diag([0.]+[penalty]*len(use)), A.T@y)
        return test.market_mu_f.to_numpy()+B@coef, dict(zip(['intercept',*use], coef))
    return fit


def normalize(z, snap):
    """Subtract each snapshot's log-sum-exp. Rows must be grouped by snapshot."""
    key = np.asarray(snap)
    starts = np.flatnonzero(np.r_[True, key[1:]!=key[:-1]])
    size = np.diff(np.r_[starts, len(z)])
    top = np.repeat(np.maximum.reduceat(z, starts), size)
    return z-top-np.repeat(np.log(np.add.reduceat(np.exp(z-top), starts)), size)


def pool(train, test, penalty=POOL_PENALTY):
    """Logarithmic pool of market and model bin probabilities, shrunk toward the market."""
    def logs(f):
        return (np.log(f.p_market.clip(lower=EPS).to_numpy()),
                np.log(f.p_model.clip(lower=EPS).to_numpy()))
    lm, lf = logs(train)
    win = train.outcome.to_numpy()==1

    def loss(w):
        return -normalize(w[0]*lm+w[1]*lf, train.snap)[win].sum()+penalty*((w[0]-1)**2+w[1]**2)
    w = minimize(loss, [1.,0.], method='BFGS').x
    lm, lf = logs(test)
    return np.exp(normalize(w[0]*lm+w[1]*lf, test.snap)), dict(market_weight=w[0], model_weight=w[1])


def evaluate(quotes, settlements, model=None, warmup=WARMUP_DAYS):
    """Bin-level probabilities for every source, snapshot features and fitted parameters."""
    lad = ladder(quotes, settlements)
    snap = implied(lad)
    lad['p_market_normal'] = ladder_probabilities(lad, snap.market_mu_f, snap.market_sd_f)
    snap = snap.join(history(snap, pricing_errors(snap)))
    if model is not None:
        attach_model(lad, snap, model)
    else:
        lad['p_model'], snap['model_mu_f'], snap['model_minus_market_f'] = np.nan, np.nan, np.nan
    fits = []
    for name, cols, need in [('debiased', BIAS, None),
                             ('corrected', BIAS+['model_minus_market_f'], 'model_minus_market_f')]:
        mu, info = walk(snap, debias(cols), need, warmup)
        snap[name+'_mu_f'] = mu
        lad['p_'+name] = ladder_probabilities(lad, mu, snap.market_sd_f)
        fits.append(info.assign(source=name))
    lad['p_pool'], info = walk(lad, pool, 'p_model', warmup)
    fits.append(info.assign(source='pool'))
    return lad, snap, pd.concat(fits, ignore_index=True)


def scored(lad, snap):
    """Per-snapshot log loss and Brier score for every available source."""
    rows = []
    for source in SOURCES:
        nll, brier = snapshot_scores(lad, 'p_'+source)
        rows.append(snap[['date','ts_utc','hour','regime']].assign(
            snap=snap.index, source=source, nll=nll, brier=brier))
    return pd.concat(rows, ignore_index=True).dropna(subset=['nll'])


def summarize(scores):
    both = pd.concat([scores.assign(regime='all'), scores])
    return both.groupby(['source','regime','hour']).agg(
        snapshots=('nll','size'), nll=('nll','mean'), brier=('brier','mean')).reset_index()


def contrasts(scores):
    """Paired differences against the market price at the same snapshots. Negative is better."""
    market = scores[scores.source.eq('market')].set_index('snap')[['nll','brier']]
    rows = []
    for (source, hour), g in scores[scores.source.ne('market')].groupby(['source','hour']):
        g = g.sort_values('date')
        base = market.loc[g.snap]
        delta = {(source, m): g[m].to_numpy()-base[m].to_numpy() for m in ('nll','brier')}
        ci = paired_intervals(delta).rename(columns={'reference':'metric','delta_mse':'difference'})
        rows.append(ci.assign(hour=hour, snapshots=len(g)))
    cols = ['model','metric','hour','snapshots','difference','lo','hi']
    return pd.concat(rows, ignore_index=True)[cols] if rows else pd.DataFrame(columns=cols)


def calibration(lad):
    """Normalized market price against realized frequency, by time of day."""
    s = lad[lad.outcome.notna()]
    window = pd.cut(s.hour, [-48,0,6,12,18,48], right=False,
                    labels=['day before','00-06','06-12','12-18','18-close']).rename('window')
    bucket = pd.cut(s.p_market, PRICES, include_lowest=True).rename('price_bucket')
    return s.groupby([window, bucket], observed=True).agg(
        bins=('outcome','size'), price=('p_market','mean'), frequency=('outcome','mean')).reset_index()


def fee(price, contracts=CONTRACTS, rate=FEE_RATE):
    """Per-contract taker fee: rate*C*P*(1-P) for the order, rounded up to the next cent."""
    return np.ceil(np.round(rate*contracts*price*(1-price)*100, 6))/100/contracts


def trades(lad, source, threshold=THRESHOLD):
    """Buy one side of a settled bin when expected value per contract after fees beats the threshold.

    YES costs the ask. NO costs one minus the bid. Fills assume the quoted
    price was available for CONTRACTS contracts, which hourly candles do not show.
    """
    p, bid, ask = lad['p_'+source], lad.yes_bid, lad.yes_ask
    yes = (p-ask-fee(ask)).where(ask.lt(1))
    no = (bid-p-fee(1-bid)).where(bid.gt(0))
    buy_yes = yes.fillna(-np.inf) >= no.fillna(-np.inf)
    edge = yes.where(buy_yes, no)
    take = edge.gt(threshold) & lad.outcome.notna()
    price = ask.where(buy_yes, 1-bid)
    win = lad.outcome.where(buy_yes, 1-lad.outcome)
    t = lad.loc[take, ['snap','date','ts_utc','hour','regime','ticker','lower','upper']].copy()
    t['source'], t['side'] = source, np.where(buy_yes[take], 'yes', 'no')
    t['price'], t['edge'], t['pnl'] = price[take], edge[take], (win-price-fee(price))[take]
    return t


def trade_summary(lad, snap):
    """Trades and profit per contract by source and hour. Days without a trade count as zero."""
    rows = []
    for source in SOURCES[1:]:
        t = trades(lad, source)
        live = lad.groupby('snap')['p_'+source].first().notna() & snap.settled_f.notna()
        for hour, s in snap[live].groupby('hour'):
            s = s.sort_values('date')
            daily = t.groupby('snap').pnl.sum().reindex(s.index, fill_value=0.)
            ci = paired_intervals({(source, 'none'): daily.to_numpy()})
            h = t[t.hour.eq(hour)]
            rows.append(dict(source=source, hour=hour, snapshots=len(s), trades=len(h),
                             mean_edge=h.edge.mean(), mean_pnl=h.pnl.mean(), total_pnl=h.pnl.sum(),
                             daily_pnl=daily.mean(), daily_lo=ci.lo.item(), daily_hi=ci.hi.item()))
    return pd.DataFrame(rows)


def report(lad, snap, fits, out=OUT):
    out = Path(out)
    out.mkdir(exist_ok=True)
    scores = scored(lad, snap)
    summary, paired = summarize(scores), contrasts(scores)
    money = trade_summary(lad, snap)
    snap.to_csv(out/'market_snapshots.csv', index=False)
    cols = ['date','ts_utc','hour','regime','ticker','lower','upper','yes_bid','yes_ask','outcome']
    lad[cols+['p_'+s for s in SOURCES]].to_csv(out/'market_bins.csv.gz', index=False,
                                               compression={'method':'gzip','mtime':0})
    summary.to_csv(out/'market_scores.csv', index=False)
    paired.to_csv(out/'market_contrasts.csv', index=False)
    calibration(lad).to_csv(out/'market_calibration.csv', index=False)
    money.to_csv(out/'market_trades.csv', index=False)
    fits.to_csv(out/'market_fits.csv', index=False)
    at = summary[summary.hour.eq(REFERENCE_HOUR)]
    print(f'{lad.snap.nunique()} snapshots, {lad.date.nunique()} events, '
          f'{lad.attrs.get("dropped", 0)} incomplete snapshots dropped')
    print(at.round(4).to_string(index=False))
    if len(money):
        print(money[money.hour.eq(REFERENCE_HOUR)].round(4).to_string(index=False))
    return summary, paired, money


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--quotes', type=Path, default=DATA/'quotes.csv.gz')
    a.add_argument('--settlements', type=Path, default=DATA/'settlements.csv')
    a.add_argument('--model', type=Path, help='date, ts_utc, location_f, sd_f[, floor_f], '
                   'or a Lab 06 distribution_predictions file')
    a.add_argument('--out', type=Path, default=OUT)
    args = a.parse_args(argv)
    quotes, settlements = load(args.quotes, args.settlements)
    model = None
    if args.model:
        model = pd.read_csv(args.model)
        if 'weather_sd_f' in model:
            model = lab06(args.model)
    report(*evaluate(quotes, settlements, model), out=args.out)


if __name__ == '__main__':
    main()
