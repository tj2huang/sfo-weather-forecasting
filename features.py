"""Feature definitions and point-in-time joins for the SFO morning forecast."""
from pathlib import Path
from io import StringIO
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ['sin_year','cos_year','nbs_forecast_f','signed_gap',
        'gfs_revision_net_24h_f','nbs_revision_net_24h_f',
        'remaining_warming_f','sfo_dew_gap_f','sfo_low_ceiling','sfo_westerly_kt',
        'sfo_wind_kt','coast_gap_f','pressure_gap_hpa','bay_gap_f']
GROUPS = {
    'clouds':['low_3h_ago','ceiling_capped_ft','visibility_mi','coast_low','oak_low'],
    'warming':['temp_change_1h','temp_change_3h','dew_change_3h'],
    'flow':['west_change_3h','pressure_change_3h','gradient_change_3h'],
    'inland':['sjc_gap_f','lvk_gap_f','sac_gap_f'],
    'guidance':['nbm_xnd_f','disagreement_f','gfs_revision_std_24h_f','nbs_revision_std_24h_f'],
}
LINEAR = {'sin_year','cos_year','sfo_low_ceiling','low_3h_ago','coast_low','oak_low'}

def snapshot(reports, station, cut):
    r = reports[reports.station.eq(station)].sort_values('ts',kind='stable').drop_duplicates('ts',keep='last')
    z = pd.merge_asof(pd.DataFrame({'cut':cut}),r,left_on='cut',right_on='ts',
                      tolerance=pd.Timedelta(minutes=90),allow_exact_matches=False)
    assert (z.ts.isna() | ((z.ts<cut) & (z.ts>=cut-pd.Timedelta(minutes=90)))).all()
    layers = [z[f'skyl{i}'].where(z[f'skyc{i}'].isin(['BKN','OVC','VV'])) for i in range(1,5)]
    ceil = pd.concat(layers,axis=1).min(axis=1)
    z['low'] = ceil.le(2000).astype(float).where(z.skyc1.notna())
    z['cap'] = ceil.fillna(5000).clip(upper=5000).where(z.skyc1.notna())
    z['west'] = -z.sknt*np.sin(np.deg2rad(z.drct))
    z['mslp'] = z.mslp.where(z.mslp.between(950,1050))
    return z

def difference(a,b,k):
    return (a[k]-b[k]).where((a.ts-b.ts).abs()<=pd.Timedelta(minutes=30))

def build(extended=False):
    x = pd.read_csv(ROOT/'data/guidance.csv',parse_dates=['date'])
    assert pd.DatetimeIndex(x.date).equals(pd.date_range('2021-01-01','2025-12-31'))
    decision = (x.date+pd.Timedelta(hours=9)).dt.tz_localize('America/Los_Angeles').dt.tz_convert('UTC')
    assert decision.eq(pd.to_datetime(x.decision_utc,utc=True)).all()
    for m in ['nbs','gfs']:
        assert (pd.to_datetime(x[m+'_latest_run_utc'],utc=True)+pd.Timedelta(hours=6)<=decision).all()
    r = pd.read_csv(ROOT/'data/reports.csv.gz',low_memory=False)
    r['ts'] = pd.to_datetime(r.valid,utc=True)
    def get(name,h=0):
        z = snapshot(r,name,decision-pd.Timedelta(hours=h,minutes=30))
        x[f'{name}_minus{h}h_utc'] = z.ts
        return z
    s, a, b = get('SFO'), get('SFO',1), get('SFO',3)
    sac, early, haf, oak = get('SAC'),get('SAC',3),get('HAF'),get('OAK')
    phase = 2*np.pi*(x.date.dt.dayofyear-1)/365.25
    x['sin_year'],x['cos_year'] = np.sin(phase),np.cos(phase)
    x['signed_gap'] = x.gfs_forecast_f-x.nbs_forecast_f
    x['remaining_warming_f'] = x.nbs_forecast_f-s.tmpf
    x['sfo_dew_gap_f'] = s.tmpf-s.dwpf
    x['sfo_low_ceiling'],x['sfo_westerly_kt'],x['sfo_wind_kt'] = s.low,s.west,s.sknt
    x['coast_gap_f'],x['bay_gap_f'] = difference(haf,s,'tmpf'),difference(oak,s,'tmpf')
    x['pressure_gap_hpa'] = difference(sac,s,'mslp')
    x['low_3h_ago'],x['ceiling_capped_ft'],x['visibility_mi'] = b.low,s.cap,s.vsby
    x['coast_low'],x['oak_low'] = haf.low,oak.low
    # Keep changes close to their nominal duration. Never reuse a report as its own lag.
    def delta(old,k,h):
        aligned = ((s.ts-old.ts)-pd.Timedelta(hours=h)).abs()<=pd.Timedelta(minutes=30)
        return (s[k]-old[k]).where(aligned)
    x['temp_change_1h'],x['temp_change_3h'] = delta(a,'tmpf',1),delta(b,'tmpf',3)
    x['dew_change_3h'] = delta(b,'dwpf',3)
    x['west_change_3h'],x['pressure_change_3h'] = delta(b,'west',3),delta(b,'mslp',3)
    gap = x.pressure_gap_hpa-difference(early,b,'mslp')
    x['gradient_change_3h'] = gap.where(x.pressure_change_3h.notna() &
        ((sac.ts-early.ts)-pd.Timedelta(hours=3)).abs().le(pd.Timedelta(minutes=30)))
    sjc,lvk = get('SJC'),get('LVK')
    for name,z in [('sjc',sjc),('lvk',lvk),('sac',sac)]:
        x[name+'_gap_f'] = difference(z,s,'tmpf')
    x['disagreement_f'] = x.signed_gap.abs()
    # Match the original panel's CSV serialization. Tiny rounding differences can
    # change which otherwise tied values are split by histogram trees.
    cols = BASE + sum(GROUPS.values(),[])
    x[cols] = pd.read_csv(StringIO(x[cols].to_csv(index=False)))
    if extended:
        x['sfo_north_kt'] = -s.sknt*np.cos(np.deg2rad(s.drct))
        for name,z in [('sac',sac),('sjc',sjc),('oak',oak),('lvk',lvk)]:
            x[name+'_wind_kt'] = z.sknt
            if name in ('sac','sjc'):
                x[name+'_westerly_kt'] = z.west
        for name,col in [('nbm',x.nbs_forecast_f),('temp',s.tmpf),('dew',s.dwpf)]:
            x[name+'_anomaly_f'] = col-col.shift().rolling(14,min_periods=5).mean()
        x['nbm_change_f'] = x.nbs_forecast_f.diff()
        x['warming_change_f'] = x.remaining_warming_f.diff()
        # Use all eligible SFO reports in the archive for the physical floor.
        local = r.ts.dt.tz_convert('America/Los_Angeles').dt.tz_localize(None)
        minutes = local.dt.hour*60+local.dt.minute
        eligible = r.station.eq('SFO') & minutes.between(240,509)
        highs = r.tmpf[eligible].groupby(local[eligible].dt.normalize()).max()
        x['morning_high_f'] = x.date.map(highs)
    return x
