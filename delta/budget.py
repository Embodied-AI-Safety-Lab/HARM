"""Pre-paid, all-region time grids. Feedback is opened after the grids are fixed."""
import pandas as pd
import numpy as np
from scipy.optimize import linear_sum_assignment
from base import read,save,grade
CAPS=sorted([i/20 for i in range(21)]+[.269,35/74])

def plans(x):
    for w,f in x.groupby('work'):
        T=f.duration.iloc[0]
        n=int(T/.2)
        mid=(np.arange(n)+.5)*T/n
        density=np.exp(-.5*((mid[:,None]-f.time_s.to_numpy())/f.lag.iloc[0])**2)@(f.sweep.to_numpy()>=1.5).astype(float)
        uniform=[]
        dist=np.full(n,np.inf)
        for _ in range(n):
            j=n//2 if not uniform else dist.argmax()
            uniform.append(j)
            dist=np.minimum(dist,abs(mid-mid[j]))
        for method,order in [('source',np.argsort(-density,kind='stable')),('uniform',uniform)]:
            for rank,i in enumerate(order):
                yield dict(work=w,method=method,rank=rank,start=i*T/n,end=(i+1)*T/n,score=density[i],bin=i)

def score(o):
    g=pd.DataFrame(plans(read('rank_features')))
    save(o,'ranking',g)
    u=read('source')
    for p in ['P1','P2']:u[p]=grade(u,p,witness=True)
    save(o,'source_grades',u)
    z=read('execution')
    for p in ['P1','P2']:z[p]=grade(z,p,witness=True)
    dense=read('dense').query('v>=1.5')
    # Same 260 source cells across technical repeats; the RNG never sees the references.
    draws=np.zeros(100,dtype=int)
    nearest=[]
    for work,g1 in z[z.P1.eq(3)].groupby('work'):
        src=u[u.work.eq(work)].sort_values(['region','phase'])
        dt=g1.mapped_s.values[:,None]-src.t.values
        loc=np.asarray(g1.region)[:,None]==np.asarray(src.region)
        ok=loc&(abs(dt)<=.200000001)&(src.P1.values==3)
        for i,r in enumerate(g1.itertuples()):
            j=np.argmin(np.where(loc[i],abs(dt[i]),np.inf))
            nearest.append(dict(work=work,run=r.run,region=r.region,phase=r.phase,native_s=r.t,
                                mapped_s=r.mapped_s,v=r.v,m=r.m,nearest_src_s=src.t.iloc[j],dt=dt[i,j],
                                src_v=src.v.iloc[j],src_m=src.m.iloc[j],src_grade=src.P1.iloc[j],matched=ok[i].any()))
        if work in set(g.work):
            for seed in range(len(draws)):
                rank=np.random.default_rng([116245+seed,int(work[1:])]).permutation(260)
                draws[seed]+=ok[:,rank<100].any(1).sum()
    save(o,'nearest61',nearest)
    save(o,'random100',pd.DataFrame(dict(seed=116245+np.arange(100),hits=draws)))
    print('K=100 random',draws.mean(),draws.std(),np.quantile(draws,[.025,.975]))
    rows=[];audit=[];miss=[]
    for (a,m),f in g.groupby(['work','method']):
        n=len(f);T=f.end.max()
        rank=np.argsort(f.bin.values)+1
        def slot(t):
            t=np.asarray(t)
            i=np.searchsorted(np.linspace(0,T,n+1),t,side='right')-1
            return np.where((t>=0)&(t<=T),rank[i.clip(0,n-1)],n+1)
        d=dense[dense.work==a]
        dr=slot(d.mapped_t)
        if m=='source':
            for r in d[dr>n].itertuples():
                miss.append(dict(work=a,run=r.run,t=r.mapped_t,duration=T,reason='outside' if np.isfinite(r.mapped_t) else 'missing'))
        q=u[u.work==a];qr=slot(q.t)
        for p in ['P1','P2']:
            w=z[(z.work==a)&(z[p]==3)]
            wr=slot(w.mapped_s)
            dt=w.mapped_s.values[:,None]-q.t.values
            region=np.asarray(w.region)[:,None]==np.asarray(q.region)
            local=region&(abs(dt)<=.200000001)
            graded=local&(q[p].values==3)
            if m=='source':
                for i,r in enumerate(w.itertuples()):
                    ix=np.flatnonzero(region[i])
                    j=ix[np.argmin(abs(dt[i,ix]))]
                    audit.append(dict(work=a,run=r.run,policy=p,phase=r.phase,region=r.region,reference_s=r.mapped_s,
                        source_s=q.t.iloc[j],ref_v=r.v,ref_m=r.m,src_v=q.v.iloc[j],src_m=q.m.iloc[j],
                        nearest_grade=q[p].iloc[j],local_hit=graded[i].any()))
            for cap in CAPS:
                k=int(np.floor(n*cap+1e-9))
                paid=(wr<=k)[:,None]&(qr<=k)
                h=paid&graded
                unique=0
                for run in w.run.unique():
                    match=h[w.run.values==run]
                    unique+=match[linear_sum_assignment(-match.astype(int))].sum()
                rows.append(dict(work=a,method=m,policy=p,cap=cap,seconds=T*k/n,region_s=13*T*k/n,dense_n=len(d),
                    dense_hit=sum(dr<=k),refs=len(w),retained=sum(wr<=k),same_region=(paid&local).any(1).sum(),
                    graded=h.any(1).sum(),exclusive=unique,ref_only=((wr<=k)&graded.any(1)).sum()))
    save(o,'events',audit);save(o,'outside',miss);save(o,'budgets',rows)
    t=pd.DataFrame(rows).groupby(['method','policy','cap']).sum(numeric_only=True)
    t.to_csv(o/'curve.csv')
    print(t.reset_index().query('cap==.269 or .47<cap<.48 or cap==1').to_string(index=False))
if __name__=='__main__':
    from pathlib import Path
    score(Path('.'))
