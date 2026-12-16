"""Market ladder, pricing error, blend and trading tests on synthetic quotes.

The synthetic market is centered 1°F too cold with day-to-day noise. The model
is centered on the truth's mean with less noise. Events settle at 7:10 a.m.
Pacific the next morning.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import market as mk
from distribution import probabilities

HOURS = (-12, 0, 9, 15)


def synthetic(days=150, seed=0, bias=1., noise=1.):
    rng = np.random.default_rng(seed)
    dates = pd.date_range('2026-01-14', periods=days)
    signal = 60+4*np.sin(np.arange(days)/9)
    truth = np.rint(signal+rng.normal(0, 1.5, days))
    quotes, model = [], []
    for d, date in enumerate(dates):
        low = int(np.rint(signal[d]))-5
        uppers = np.array([low, low+2, low+4, low+6, low+8])
        kinds = ['less']+['between']*4+['greater']
        floors = [np.nan, low+1, low+3, low+5, low+7, low+8]
        caps = [low+1, low+2, low+4, low+6, low+8, np.nan]
        for h in HOURS:
            ts = (date+pd.Timedelta(hours=h)).tz_localize(mk.TZ).tz_convert('UTC')
            p = probabilities(uppers, signal[d]-bias+rng.normal(0, noise), 2.)
            for j in range(6):
                quotes.append(dict(date=date.date(), ts_utc=ts.isoformat(), ticker=f'{date:%d%b}-{j}',
                                   strike_type=kinds[j], floor_strike=floors[j], cap_strike=caps[j],
                                   yes_bid=max(np.round(p[j]-.01, 2), 0),
                                   yes_ask=min(max(np.round(p[j]+.01, 2), .01), 1)))
        model.append(dict(date=date, ts_utc=(date+pd.Timedelta(hours=9)).tz_localize(mk.TZ),
                          location_f=signal[d]+rng.normal(0, .3), sd_f=1.6))
    settle = (dates+pd.Timedelta(days=1, hours=7, minutes=10)).tz_localize(mk.TZ)
    settlements = pd.DataFrame(dict(date=dates.date, settled_f=truth, settled_ts_utc=settle.tz_convert('UTC')))
    return pd.DataFrame(quotes), settlements, pd.DataFrame(model)


class LadderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.quotes, cls.settlements, cls.model = synthetic()
        cls.lad, cls.snap, cls.fits = mk.evaluate(cls.quotes, cls.settlements, cls.model)

    def test_kalshi_bounds(self):
        lower, upper = mk.bounds(['less','between','greater'], [np.nan, 57, 62], [55, 58, np.nan])
        np.testing.assert_array_equal(lower, [-np.inf, 57, 63])
        np.testing.assert_array_equal(upper, [54, 58, np.inf])
        with self.assertRaises(ValueError):
            mk.bounds(['between'], [57.5], [58])
        with self.assertRaises(ValueError):
            mk.bounds(['above'], [57], [58])

    def test_ladder_probabilities_and_outcomes(self):
        lad = self.lad
        self.assertEqual(lad.snap.nunique(), 150*len(HOURS))
        np.testing.assert_allclose(lad.p_market.groupby(lad.snap).sum(), 1)
        self.assertTrue(lad.outcome.groupby(lad.snap).sum().eq(1).all())
        self.assertEqual(sorted(lad.hour.unique()), list(HOURS))
        self.assertTrue(lad.regime.eq('NWS').all())
        for col in ['p_market_normal','p_debiased']:
            ok = lad[col].notna()
            np.testing.assert_allclose(lad[col][ok].groupby(lad.snap[ok]).sum(), 1)

    def test_incomplete_snapshots_are_dropped(self):
        q = self.quotes.copy()
        first = q.ts_utc.eq(q.ts_utc.iloc[0])
        q = q.drop(q.index[first & q.strike_type.eq('greater')])
        q.loc[q.index[1], ['yes_bid','yes_ask']] = np.nan
        lad = mk.ladder(q, self.settlements)
        self.assertEqual(lad.attrs['dropped'], 1)
        self.assertEqual(lad.snap.nunique(), 150*len(HOURS)-1)
        with self.assertRaises(ValueError):
            mk.ladder(pd.concat([self.quotes, self.quotes.iloc[:1]]), self.settlements)

    def test_normal_fit_recovers_parameters(self):
        upper = np.array([[54,56,58,60,62]]*3)
        mu, sd = np.array([58.3, 55.1, 61.7]), np.array([2.1, 1.4, 3.])
        p = (1-6*mk.TICK_FLOOR)*probabilities(upper, mu, sd)+mk.TICK_FLOOR
        fit_mu, fit_sd = mk.normal_fit(upper, p)
        np.testing.assert_allclose(fit_mu, mu, atol=1e-3)
        np.testing.assert_allclose(fit_sd, sd, atol=1e-3)
        fit_mu, fit_sd = mk.normal_fit(upper, probabilities(upper, mu, sd), floor=0)
        np.testing.assert_allclose(fit_mu, mu, atol=1e-3)

    def test_normal_fit_with_one_tail_priced_near_one(self):
        # Dec 14 at 6 p.m.: '58° or below' at 98-99 cents, every other bin 0/1 cent.
        upper = np.array([[58,60,62,64,66]])
        mid = np.array([.985,.005,.005,.005,.005,.005])
        mu, sd = mk.normal_fit(upper, (mid/mid.sum())[None])
        self.assertTrue(55 <= mu[0] <= 58.5)
        self.assertLess(sd[0], 3)

    def test_missing_hours_carry_last_quote(self):
        ts = pd.date_range('2026-12-14 16:00', periods=3, freq='h', tz='UTC')
        q = pd.DataFrame(dict(date='2026-12-14', ticker=['T59']*3+['B59.5']*2, strike_type=['less']*3+['greater']*2,
                              floor_strike=[np.nan]*3+[58.]*2, cap_strike=[59.]*3+[np.nan]*2,
                              ts_utc=list(ts)+[ts[1], ts[0]], yes_bid=[.6,.7,.8,.25,.3],
                              yes_ask=[.62,.72,.82,.27,.32], volume=[5.,5,5,5,5]))
        f = mk.fill_hours(q).set_index(['ticker','ts_utc'])
        self.assertEqual(len(f), 6)
        late = f.loc[('B59.5', ts[2])]
        self.assertTrue(late.filled)
        self.assertEqual((late.yes_bid, late.yes_ask, late.volume), (.25, .27, 0.))
        self.assertFalse(f.loc[('T59', ts[2])].filled)
        settle = pd.DataFrame(dict(date=['2026-12-14'], settled_f=[59], settled_ts_utc=['2026-12-15T15:06Z']))
        self.assertEqual(mk.ladder(f.reset_index(), settle).snap.nunique(), 3)
        # A bin whose first candle comes later stays absent before it, so that snapshot is dropped.
        lad = mk.ladder(mk.fill_hours(q.iloc[[0,1,2,3]]), settle)
        self.assertEqual((lad.snap.nunique(), lad.attrs['dropped']), (2, 1))

    def test_history_uses_only_settled_days(self):
        snap = self.snap
        day = pd.Timestamp('2026-03-01')
        row = snap[snap.date.eq(day)].set_index('hour')
        # The previous day settles at 7:10 a.m., after midnight and before 9 a.m.
        self.assertEqual(row.loc[-12,'market_error_age_d'], 2)
        self.assertEqual(row.loc[0,'market_error_age_d'], 2)
        self.assertEqual(row.loc[9,'market_error_age_d'], 1)
        errors = mk.pricing_errors(snap)
        prior = errors.set_index('date').market_error_f
        self.assertAlmostEqual(row.loc[9,'market_error_last_f'], prior[day-pd.Timedelta(days=1)])
        self.assertAlmostEqual(row.loc[9,'market_bias_7d_f'],
                               prior[day-pd.Timedelta(days=7):day-pd.Timedelta(days=1)].mean())
        # A late settlement leaves the 9 a.m. snapshot with the day before.
        late = errors.copy()
        late.loc[late.date.eq(day-pd.Timedelta(days=1)),'settled_ts_utc'] += pd.Timedelta(hours=3)
        late.loc[late.date>=day,'market_error_f'] += 50
        h = mk.history(snap, late).loc[snap.index[snap.date.eq(day) & snap.hour.eq(9)][0]]
        self.assertEqual(h.market_error_age_d, 2)
        self.assertAlmostEqual(h.market_error_last_f, prior[day-pd.Timedelta(days=2)])

    def test_parameters_use_events_settled_before_month(self):
        snap, lad = self.snap.copy(), self.lad.copy()
        month = snap.date.dt.to_period('M').eq(pd.Period('2026-05'))
        cutoff = snap.ts_utc[month].min()
        later = snap.settled_ts_utc.ge(cutoff)
        before, _ = mk.walk(snap, mk.debias(mk.BIAS))
        snap.loc[later,'settled_f'] += 30
        after, _ = mk.walk(snap, mk.debias(mk.BIAS))
        np.testing.assert_allclose(after[month.to_numpy()], before[month.to_numpy()])
        self.assertTrue(np.isfinite(before[month.to_numpy()]).all())
        # The pool only runs where the model exists, so its cutoff is May 1 at 9 a.m.
        rows = (lad.date.dt.to_period('M').eq(pd.Period('2026-05')) & lad.p_model.notna()).to_numpy()
        cutoff = lad.ts_utc[rows].min()
        before, _ = mk.walk(lad, mk.pool, 'p_model')
        lad.loc[lad.settled_ts_utc.ge(cutoff),'outcome'] = 1-lad.outcome
        after, _ = mk.walk(lad, mk.pool, 'p_model')
        np.testing.assert_allclose(after[rows], before[rows])

    def test_debias_finds_cold_market(self):
        fits = self.fits[self.fits.source.eq('debiased') & self.fits.hour.eq(9)]
        self.assertTrue(fits.intercept.between(.6, 1.4).all())
        s = mk.scored(self.lad, self.snap)
        nine = s[s.hour.eq(9)].pivot(index='snap', columns='source', values='nll').dropna()
        self.assertLess(nine.debiased.mean(), nine.market_normal.mean())

    def test_pool_weights_informative_model(self):
        fits = self.fits[self.fits.source.eq('pool')]
        self.assertTrue(set(fits.hour) == {9})
        self.assertTrue((fits.model_weight > .2).all())
        s = mk.scored(self.lad, self.snap)
        nine = s[s.hour.eq(9)].pivot(index='snap', columns='source', values='nll').dropna()
        self.assertLess(nine['pool'].mean(), nine.market.mean())

    def test_pool_shrinks_to_market(self):
        lad = self.lad[self.lad.p_model.notna()]
        p, info = mk.pool(lad, lad, penalty=1e9)
        self.assertAlmostEqual(info['market_weight'], 1, places=5)
        self.assertAlmostEqual(info['model_weight'], 0, places=5)
        expect = lad.p_market.clip(lower=mk.EPS)
        np.testing.assert_allclose(p, expect/expect.groupby(lad.snap).transform('sum'), atol=1e-6)

    def test_scores(self):
        lad = pd.DataFrame(dict(snap=[0,0], outcome=[0.,1.], p=[.25,.75]))
        nll, brier = mk.snapshot_scores(lad, 'p')
        self.assertAlmostEqual(nll[0], -np.log(.75))
        self.assertAlmostEqual(brier[0], .125)

    def test_fees_and_trades(self):
        self.assertAlmostEqual(mk.fee(.5, 1), .02)
        self.assertAlmostEqual(mk.fee(.5, 10), .018)
        self.assertAlmostEqual(mk.fee(.5, 100), .0175)
        self.assertAlmostEqual(mk.fee(.05, 1), .01)
        # Trading on the market's own midpoint never clears spread and fees.
        self.assertTrue(mk.trades(self.lad, 'market').empty)
        lad = pd.DataFrame(dict(snap=[0,0], date=pd.Timestamp('2026-03-01'), ts_utc=pd.Timestamp('2026-03-01', tz='UTC'),
                                hour=9., regime='NWS', ticker=['a','b'], lower=[-np.inf,59], upper=[58,np.inf],
                                yes_bid=[.58,.30], yes_ask=[.60,.32], outcome=[1.,0.], p_x=[.8,.2]))
        t = mk.trades(lad, 'x').set_index('ticker')
        self.assertEqual(list(t.side), ['yes','no'])
        self.assertAlmostEqual(t.loc['a','pnl'], 1-.6-mk.fee(.6))
        self.assertAlmostEqual(t.loc['b','pnl'], 1-.7-mk.fee(.7))
        self.assertAlmostEqual(t.loc['b','edge'], .8-.7-mk.fee(.7))

    def test_lab06_forecasts_are_issued_at_nine(self):
        m = mk.lab06()
        self.assertTrue(m.ts_utc.dt.tz_convert(mk.TZ).dt.hour.eq(9).all())
        self.assertEqual(m.ts_utc.iloc[0], pd.Timestamp('2023-01-01 17:00', tz='UTC'))
        self.assertFalse(m[['location_f','sd_f','floor_f']].isna().any().any())

    def test_report_writes_outputs(self):
        with tempfile.TemporaryDirectory() as out:
            summary, paired, money = mk.report(self.lad, self.snap, self.fits, out)
            names = {p.name for p in Path(out).iterdir()}
        self.assertTrue({'market_scores.csv','market_contrasts.csv','market_trades.csv',
                         'market_calibration.csv','market_fits.csv','market_snapshots.csv',
                         'market_bins.csv.gz'} <= names)
        self.assertEqual(set(summary.source), set(mk.SOURCES))
        self.assertTrue(np.isfinite(paired[['difference','lo','hi']]).all().all())
        self.assertFalse(money.empty)


if __name__ == '__main__':
    unittest.main()
