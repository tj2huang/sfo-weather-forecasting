"""Point-in-time, scoring, and integer probability tests for Lab 06."""
import unittest
import numpy as np
import pandas as pd
from scipy.special import ndtr

import distribution as dist
import mean
from study import GAP, OUT, START


class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = mean.build(extended=True)
        cls.p = pd.read_csv(OUT/'distribution_predictions.csv',parse_dates=['date','last_label'])

    def test_saved_forecasts(self):
        p = self.p
        self.assertTrue(pd.DatetimeIndex(p.date).equals(pd.date_range(START,'2025-12-31')))
        self.assertTrue((p.last_label == p.date.dt.to_period('M').dt.start_time-GAP).all())
        f = pd.read_csv(OUT/'mean_predictions.csv')
        old = pd.read_csv(OUT/'lag_predictions.csv')
        for k in ['gam_lag2','trees_lag2']:
            np.testing.assert_allclose(f[k],old[k],atol=1e-9)
        np.testing.assert_allclose(f.kernel,p.location_f)
        self.assertAlmostEqual(np.sqrt(((f.kernel-f.target_high_f)**2).mean()),2.134897,places=5)
        self.assertTrue((p.expected_high_f>=p.morning_high_f.round()).all())
        self.assertTrue((p.sd_f>0).all())
        self.assertTrue((p.q05_f>=p.morning_high_f.round()).all())
        self.assertTrue((p.q05_f<=p.q50_f).all() and (p.q50_f<=p.q95_f).all())

    def test_lag_availability(self):
        x = self.x.copy()
        i = x.index[x.date=='2023-01-01'][0]
        x.loc[i:,'target_high_f'] += 10
        before,after = (mean.with_history(q)[mean.HISTORY] for q in (self.x,x))
        pd.testing.assert_frame_equal(before.loc[:i+1],after.loc[:i+1])
        self.assertEqual(after.loc[i+2,'error_lag2_f']-before.loc[i+2,'error_lag2_f'],10)
        self.assertAlmostEqual(after.loc[i+2,'recent_bias_f']-before.loc[i+2,'recent_bias_f'],10/7)
        with self.assertRaises(ValueError):
            mean.with_history(x.drop(i))

    def test_replay_without_future_labels_or_weather(self):
        # All outcomes after Jan 13 may be unavailable for the Jan 15 forecast.
        x = self.x[self.x.date<'2023-02-01'].copy()
        x.loc[x.date>'2023-01-13','target_high_f'] = np.nan
        x.loc[x.date>'2023-01-15',mean.WEATHER] = 500
        p = mean.walk(x,comparisons=False)
        q = dist.daily(dist.scales(x,p))
        cols = ['location_f','weather_sd_f','expected_high_f','p1','p6']
        np.testing.assert_allclose(q[cols].iloc[:15],self.p[cols].iloc[:15],atol=1e-8)

    def test_variance_fit_has_monthly_embargo(self):
        # Hold predictions fixed to isolate the dates used for fitting the scale.
        x = self.x[self.x.date<'2023-02-01'].copy()
        p = mean.walk(x,comparisons=False)
        x.loc[x.date>'2022-12-30','target_high_f'] += 50
        cols = ['constant_sd_f','xnd_sd_f','weather_sd_f']
        np.testing.assert_allclose(dist.scales(x,p)[cols],self.p[cols].iloc[:31],atol=1e-8)

    def test_ladder_and_scores(self):
        p = self.p
        for family in ('normal','t8'):
            losses,bins,truth = dist.evaluate(p,'weather',family)
            self.assertTrue(np.isfinite(losses).all().all())
            self.assertTrue((bins>=0).all())
            np.testing.assert_allclose(bins.sum(axis=1),1,atol=1e-12)
            pmf,_ = dist.forecast(p,'weather',family)
            for j,offset in enumerate(dist.OFFSETS):
                cut = p.nbs_forecast_f.to_numpy()+offset
                mask = dist.GRID<=cut[:,None]
                np.testing.assert_allclose((pmf*mask).sum(axis=1),bins[:,:j+1].sum(axis=1),atol=1e-12)
                np.testing.assert_array_equal(truth[:,:j+1].sum(axis=1),p.target_high_f.round()<=cut)
            if family=='normal':
                np.testing.assert_allclose(p[[f'p{k}' for k in range(1,7)]],bins,atol=1e-12)
                self.assertAlmostEqual(losses.brier.mean(),.71139,places=5)
                self.assertAlmostEqual(losses.crps.mean(),1.15458,places=5)

    def test_integer_edges_and_tails(self):
        mass = dist.probabilities([64,66,68],66,2)
        self.assertAlmostEqual(mass[1],ndtr(.25)-ndtr(-.75))
        self.assertAlmostEqual(mass[-1],ndtr(-1.25))
        self.assertGreater(dist.probabilities([90],66,2)[-1],0)
        np.testing.assert_allclose(dist.probabilities([64,66],66,2,66),[0,ndtr(.25),ndtr(-.25)])
        for cuts in ([66,66],[67,65],[65.5],[],[np.nan]):
            with self.assertRaises(ValueError):
                dist.probabilities(cuts,66,2)
        with self.assertRaises(ValueError):
            dist.probabilities([64],66,0)


if __name__ == '__main__':
    unittest.main()
