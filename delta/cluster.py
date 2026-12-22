import ctypes as ct
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage,fcluster
from pathlib import Path

def group(o):
    bank=np.load('data/bank.npz',allow_pickle=False)
    d=pd.DataFrame({k:bank[k] for k in ('model','region','speed')})
    d['bucket']=np.floor(d.speed/.1).astype(int)
    x=bank['x']
    assert np.isfinite(x).all() and x.shape==(len(d),20)
    band=ct.CDLL(str(Path('.band.so').resolve())).band
    ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    band.argtypes=[ptr,ct.c_int,ptr];band.restype=None
    label=np.zeros(len(d),int)
    count=0
    for _,idx in d.groupby(['model','region','bucket']).indices.items():
        n=len(idx)
        if n==1:
            y=np.ones(1,int)
        else:
            dist=np.empty(n*(n-1)//2)
            band(np.ascontiguousarray(x[idx]),n,dist)
            y=fcluster(linkage(dist,method='complete'),.15,criterion='distance')
        label[idx]=count+y
        count+=y.max()
    np.save(o/'partition.npy',label)
    d['cluster']=label
    z=d.groupby('model').cluster.agg(['size','nunique'])
    z.to_csv(o/'clusters.csv')
    print(z,count)
    d['variant']=np.load('data/variant.npy')
    price=pd.read_csv('data/pricing.csv.gz')
    e=d.merge(price,on='variant')
    assert (e.model==e.spec).all() and len(e)==231419
    e['intensity']=np.searchsorted([1.8,2.1,2.6,4],e.speed,side='right')
    e.groupby(['region','intensity']).size().to_csv(o/'coarse.csv')
    design=pd.read_csv('data/reference_design.csv.gz')
    rows=[]
    import json
    for spec,g in e.groupby('spec'):
        by=g.groupby('listing').cluster.agg(set).to_dict()
        items=sorted(by)
        cost=g.groupby('listing').duration_s.first().to_dict()
        vmax=g.groupby('listing').peak.first().to_dict()
        limit=min(8,len(items));cap=sum(cost.values())*limit/len(items)
        for row in design[design.spec==spec].itertuples():
            for kind in ('archived_r2','independent'):
                seed=116245+row.seed if row.seed>=0 else None
                if kind=='archived_r2':
                    keys=json.loads(row.selected)
                else:
                    keys=[];seen=set();s=0.
                    pool=list(np.random.default_rng(seed).permutation(items)) if seed else items.copy()
                    while len(keys)<limit:
                        pool=[i for i in pool if s+cost[i]<=cap+1e-6]
                        if not pool:break
                        i=pool[0] if seed else min(pool,key=lambda j:(-len(by[j]-seen) if row.seed==-2 else 0,-vmax[j],j))
                        pool.remove(i);keys.append(int(i));seen.update(by[i]);s+=cost[i]
                s=sum(cost[i] for i in keys)
                assert len(set(keys))==len(keys)<=limit and s<=cap+1e-6
                rows.append(dict(spec=spec,kind=kind,policy=row.policy,trial=row.seed,
                                 seed=seed if kind=='independent' else None,seconds=s,cap=cap,n=len(keys),
                                 covered=len(set.union(set(),*(by[i] for i in keys))),selected=keys))
    r=pd.DataFrame(rows)
    r.to_csv(o/'selection.csv',index=False)
    r.groupby(['spec','kind','policy']).agg(covered=('covered','mean'),sd=('covered',lambda z:z.std(ddof=0)),seconds=('seconds','mean'),cap=('cap','mean'),n=('n','mean')).to_csv(o/'sampling.csv')
if __name__=='__main__':group(Path('.'))
