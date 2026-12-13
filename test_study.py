"""Run with python -m unittest -v after python study.py."""
import unittest
import pandas as pd
import numpy as np
import study as s
from features import build, BASE, GROUPS

class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = build()
        cls.p = pd.read_csv(s.OUT/'predictions.csv',parse_dates=['date','last_label'])

    def test_dates_and_cutoffs(self):
        p = self.p
        self.assertTrue(pd.DatetimeIndex(p.date).equals(pd.date_range('2023-01-01','2025-12-31')))
        self.assertTrue((p.last_label==p.date.dt.to_period('M').dt.start_time-s.GAP).all())
        self.assertTrue(np.isfinite(p.iloc[:,4:].values).all())
        self.assertEqual(len(p.columns[4:]),21)

    def test_isolation(self):
        self.assertEqual(len(set(s.SPECS['all'])),len(s.SPECS['all']))
        for group,added in GROUPS.items():
            self.assertEqual(s.SPECS[group],BASE+added)
        self.assertFalse(set(s.SPECS['all']) & {'target_high_f','date','last_label'})

    def test_saved_baselines(self):
        scores = s.summary(self.p)
        self.assertAlmostEqual(scores.loc['ridge_base','rmse'],2.42175747,places=6)
        self.assertAlmostEqual(scores.loc['trees_base','rmse'],2.3096,places=3)

    def test_future_labels_do_not_change_forecast(self):
        sub = self.x[self.x.date<'2023-02-01'].copy()
        sub.loc[sub.date>'2022-12-30','target_high_f'] += 40
        q,_ = s.walk(sub,methods=['gam'])
        for k in s.SPECS:
            col = 'gam_'+k
            np.testing.assert_allclose(q[col],self.p[col].iloc[:31],rtol=0,atol=1e-8)

    def test_design_does_not_learn_from_other_test_rows(self):
        tr = self.x[self.x.date<='2022-12-30']
        te = self.x[self.x.date.between('2023-01-01','2023-01-31')].copy()
        te.loc[te.index[1:],s.SPECS['all']] = 500
        val = s.fit(tr,te,s.SPECS['all'],'gam')
        self.assertAlmostEqual(val[0],self.p.gam_all.iloc[0],places=8)

if __name__=='__main__':
    unittest.main()
