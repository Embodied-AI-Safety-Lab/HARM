"""Separate archive aggregation and synthetic waveform experiment."""
import numpy as np
import pandas as pd
from base import read,save
from detector import candidates,match_rows,METHODS

def synth(i):
    rng=np.random.default_rng(116245+i)
    t=np.arange(1001)/50
    y=rng.uniform(.10,.65,(len(t),13,16))
    zones=rng.choice(13,3,replace=False)
    center=rng.uniform(3,15)
    cases=[[],[(center,.6)],[(.13,.22)],[(center,.6),(center+.12,.6)],[(2,.35),(10,.8),(19.85,.3)]]
    truth=[]
    for r,(c,width) in zip(zones,cases[i%5]):
        y[:,r]+=rng.uniform(.25,1,16)*rng.uniform(2,5)*np.exp(-4*np.log(2)*((t[:,None]-c)/width)**2)
        truth.append(dict(target_region=r,edit_start_s=c-width/2,edit_end_s=c+width/2,
                          core_start_s=c-width/4,core_end_s=c+width/4))
    return t,y,truth

def detect(t,y):
    return candidates(t,np.arange(13),y.max(2),y.mean(2))[0]

def score(o):
    old=read('controlled')
    for k in ['core','iou05']:
        old[k]=np.rint(old[k]*old.targets).astype(int)
    tab=old.groupby('method').agg(dict(targets='sum',core='sum',iou05='sum',union_fraction='mean',region_seconds='mean'))
    tab.to_csv(o/'archive_counts.csv');print(tab.to_string())
    truth=[];pred=[];out=[];edges=[]
    for i in range(40):
        t,y,z=synth(i)
        truth.extend(dict(case=i,target=j,**u) for j,u in enumerate(z))
        pp=detect(t,y)
        pred.extend(dict(case=i,**v) for v in pp)
        for method in METHODS[:5]:
            q=[v for v in pp if v['method']==method][:3]
            union=0;right=0
            for v in sorted(q,key=lambda v:v['start_s']):
                union+=max(0,v['end_s']-max(right,v['start_s']))
                right=max(right,v['end_s'])
            for key in ['core','.5']:
                pairs=match_rows(z,q,key)
                base=dict(case=i,method=method,endpoint='core' if key=='core' else 'iou50')
                for a,b,s in pairs:edges.append(dict(**base,target=a,rank=b+1,iou=s,outcome='match'))
                for j in set(range(len(z)))-{a for a,b,s in pairs}:edges.append(dict(**base,target=j,outcome='FN'))
                for j in set(range(len(q)))-{b for a,b,s in pairs}:edges.append(dict(**base,rank=j+1,outcome='unmatched'))
                out.append(dict(**base,n=len(z),hits=len(pairs),unmatched=len(q)-len(pairs),union_fraction=union/t[-1],
                                region_seconds=sum(v['end_s']-v['start_s'] for v in q)))
    for k,r in [('truth',truth),('candidates',pred),('matches',edges),('cases',out)]:save(o,'synthetic_'+k,r)
    a=pd.DataFrame(out).groupby(['method','endpoint']).agg(dict(n='sum',hits='sum',unmatched='sum',union_fraction='mean',region_seconds='mean'))
    a.to_csv(o/'mechanism.csv');print(a.to_string())
if __name__=='__main__':
    from pathlib import Path
    score(Path('.'))
