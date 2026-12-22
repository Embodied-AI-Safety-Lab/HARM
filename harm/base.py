from pathlib import Path
from functools import lru_cache
import pandas as pd
import numpy as np
from products import product
import json,time
ROOT=Path(__file__).resolve().parents[1]
def read(s):return pd.read_csv(ROOT/'data'/(s+'.csv.gz'),float_precision='round_trip')
def save(o,k,d):
    pd.DataFrame(d).to_csv(o/(k+'.csv'),index=False,na_rep='NA',float_format='%.12g')
def ratio(a,b):return float(a/b) if b else None
def interval(a,b=None):
    x=np.asarray(a,float)
    y=np.ones(len(x)) if b is None else np.asarray(b,float)
    w=np.random.default_rng(20261216).multinomial(len(x),[1/len(x)]*len(x),2000)
    n=product(w,y);v=product(w,x)[n>0]/n[n>0]
    return np.quantile(v,[.025,.975]).tolist() if len(v) else [None,None]
def geometry(s):
    if s=='torso':return 'flat'
    return 'blunt' if s.endswith(('hand','foot')) else 'cylindrical'
@lru_cache(None)
def database():
    return read('conditions'),read('pain_model')
def grade(z,policy='P1',delta=0.,omit=False,witness=False):
    # Both dimensions must pass on the same candidate. Record order breaks ties.
    db,pain=database()
    v=z.v.to_numpy(float);m=z.m.to_numpy(float)
    ok=np.isfinite(v)&np.isfinite(m)&(v>=.001)&(m>0)
    tiers=np.zeros(len(v),np.int8)
    rec=np.full(len(v),'',object)
    shapes={r:geometry(r) for r in z.region.unique()}
    geom=z.region.map(shapes).values
    masks={k:geom==k for k in set(shapes.values())}
    for row in pain[pain.policy==('allowed' if policy=='P4' else 'extended')].itertuples():
        h=ok&(tiers==0)&(v*v>=row.a+row.b/np.where(ok,m,1))
        tiers[h]=1
        if witness:rec[h]='T1_boundary:'+row.target
    for row in db.itertuples():
        if (omit and row.study=='Cormier2010') or (policy=='P4' and not row.bound):continue
        h=ok&(tiers<row.tier)&(v>=row.velocity_ms*(1-delta))&(m>=row.mass_kg*(1-delta))
        if policy=='P2':h&=masks.get(row.contact_geometry,False)
        elif row.contact_geometry not in ('blunt','flat','cylindrical','unreported_conservative'):continue
        tiers[h]=row.tier
        if witness:rec[h]=row.id
    tiers[~ok]=4
    if witness:z[policy+'_id']=rec
    return tiers
def aggregate(arr):
    a=np.asarray(arr)
    return int(a[a!=4].max()) if (a!=4).any() else 4
def matrix(y,p):
    y=np.asarray(y,bool);p=np.asarray(p,bool)
    a,b,c,d=map(int,[(y&p).sum(),(~y&p).sum(),(~y&~p).sum(),(y&~p).sum()])
    return dict(counts=[a,b,c,d],recall=ratio(a,a+d),precision=ratio(a,a+b),FPR=ratio(b,b+c),FNR=ratio(d,a+d),accuracy=ratio(a+c,len(p)))
