"""Create the small offline snapshots from the archived IEM files (optional)."""
import argparse
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
STATIONS = ['SFO','SAC','HAF','OAK','SJC','LVK']
COLUMNS = ['station','valid','tmpf','dwpf','sknt','drct','mslp','vsby'] + [
    f'sky{c}{i}' for i in range(1,5) for c in 'cl']

def build(raw, panel):
    x = pd.read_csv(panel)
    x = x[x.date.between('2021-01-01','2025-12-31')]
    fields = list(x.columns[:list(x.columns).index('disagreement_f')])
    assert fields[-1]=='nbm_xnd_f' and len(x)==1826
    x[fields].to_csv(ROOT/'data/guidance.csv',index=False)
    rows = []
    for name in STATIONS:
        path, = raw.glob(name+'_*.csv.gz')
        r = pd.read_csv(path,usecols=COLUMNS,na_values=['M','T'],low_memory=False)
        t = pd.to_datetime(r.valid,utc=True).dt.tz_convert('America/Los_Angeles')
        # Cover all candidate observations, including the 90-minute lookback.
        ok = t.dt.year.between(2021,2025) & (t.dt.hour*60+t.dt.minute).between(240,509)
        rows.append(r[ok])
    pd.concat(rows)[COLUMNS].to_csv(ROOT/'data/reports.csv.gz',index=False,
                                   compression={'method':'gzip','mtime':0})

if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path,help='Directory of per-station IEM report archives')
    p.add_argument('panel',type=Path,help='Prior morning guidance and labels CSV')
    args = p.parse_args()
    build(args.raw,args.panel)
