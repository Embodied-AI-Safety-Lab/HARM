"""Cross-check important rows against their underlying outputs, not a stored PASS flag."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]
o=root/'results'
def load(k):return pd.read_csv(o/k)
z=load('E8/case_120.csv').query('frame==983').set_index('region')
s,f=z.loc['right_shin'],z.loc['right_foot']
assert s.v<f.v and s.m>f.m and s.P1==2 and s.P2==1 and f.P1==1 and s.P1_id=='R205'
t=load('E7/listing_results.csv')
assert t.listing.is_unique and t.spec.nunique()==7
assert len(t)==2553 and (t.P1==3).sum()==1242 and (t.P1==4).sum()==2
assert (t[t.limits=='PASS'].P1==3).sum()==65
assert len(load('E7/event_distribution.csv')) and load('E7/event_distribution.csv').events.sum()==len(t)*260
for file in ['sampling.csv','sampling_fresh.csv']:
    a=load('E6/'+file)
    assert len(a)==364 and (a.seconds<=a.cap_s+1e-6).all()
    assert a[a.policy=='random'].groupby('spec').size().eq(50).all()
p=load('E3/matched.csv')
obs=p[p.test & (p.policy=='P1')].groupby('name')[['hit','n']].sum()
assert obs.loc['HARM'].tolist()==[102,230] and obs.loc['MuJoCo'].tolist()==[26,230]
assert len(load('verification.csv'))==81 and load('verification.csv').status.eq('PASS').all()
print('PASS: case 120, physical cells, limits, sampling, local matches and verification report')
