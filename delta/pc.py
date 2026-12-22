"""Historical scoring. Region maxima and ordered events are different tasks."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,kendalltau
from base import read,save

def score(o):
    groups=read('physical').groupby('group')
    m=groups.median(numeric_only=True)
    rows=[];support=[]
    for y,k in zip(['K_link_speed_p95_m_per_s','S_surface_occupancy_voxel_volume_m3','S_fixed_root_maximum_reach_m','D_planar_displacement_m'],'kssd'):
        x='trajectory_'+k+'_source_space_proxy'
        allowed=m['support_'+y[0]].eq(1)
        q=m.loc[allowed,[x,y]].dropna()
        for group,(src,ref) in m[[x,y]].iterrows():
            why=';'.join(key for key,val in [('no_source',src),('no_physical',ref)] if pd.isna(val))
            repeats=groups[y].count()[group]
            if repeats<3:why+=f';valid_repeats={repeats}'
            support.append(dict(group=group,measure=y,x=src,y=ref,status='common' if allowed[group] else why or 'not_on_support'))
        rows.append(dict(measure=y,n=len(q),pool=len(m),rho=spearmanr(q[x],q[y]).statistic,tau_b=kendalltau(q[x],q[y]).statistic))
    save(o,'pairs',support);save(o,'table_iv',rows)
    print(pd.DataFrame(rows).to_string(index=False))
    src=read('proxy');vid=read('video')
    def rank(d,k):
        r=d.dropna(subset=[k]).sort_values(['group',k,'region','phase'],ascending=[True,False,True,True])
        r=r.groupby('group').head(3).copy()
        r['event_rank']=r.groupby('group').cumcount()+1
        return r
    scores=[];top=[];cues=['sweep','translation','rotation']
    for k in cues[:2]:
        ref=rank(src,k).groupby('group').first().region
        v=rank(vid,k)
        gate=read('gate').set_index('group')
        v=v[(v.groupby('group').region.transform('size')==3)&v.group.map(gate[k+'_available'])]
        v['channel']=k
        top.append(v[['group','channel','region','phase','event_rank']])
        for g in vid.group.unique():
            regs=v.loc[v.group==g,'region'].tolist()
            scores.append(dict(group=g,cue=k,target=ref[g],eligible=bool(regs),top1=int(regs[0]==ref[g]) if regs else None,top3=int(ref[g] in regs) if regs else None))
    save(o,'video_rank',pd.concat(top));save(o,'video_scored',scores)
    tab=pd.DataFrame(scores).groupby('cue').agg(n=('eligible','sum'),pool=('eligible','size'),top1=('top1','sum'),top3=('top3','sum'))
    tab.to_csv(o/'video_pc.csv');print(tab)
    nat=read('native')
    dense=read('historical')
    runs=[];curves=[];events=[]
    assert src.phase.min()==1 and src.phase.max()==20
    for g,n in nat.groupby('group'):
        s=src[src.group==g]
        d=dense[dense.group==g]
        T=d.duration.iloc[0]
        regions={k:list(s.groupby('region')[k].max().sort_values(ascending=False).index[:3]) for k in cues}
        cells={k:rank(s,k).phase.tolist() for k in cues}
        for row in n.itertuples():
            a=regions[row.cue]
            runs.append(dict(group=g,run=row.run,alignment=row.alignment_variant,cue=row.cue,top1=int(row.region==a[0]),top3=int(row.region in a),reference=row.region,regions='|'.join(a)))
        for K in (1,2,3):
            selected=sorted({i for k in cues for i in cells[k][:K]})
            b='|'.join(map(str,selected))
            q=n[n.alignment_variant=='normalized_progress'].copy()
            q['hit']=q.native_phase_bin.isin(selected)
            for r in q.itertuples():
                events.append(dict(group=g,run=r.run,cue=r.cue,K=K,region=r.region,target_phase=r.native_phase_bin,
                    raw_time_s=None,mapped_time_s=None,selected=b,cue_bins='|'.join(map(str,cells[r.cue][:K])),
                    status='covered' if r.hit else 'phase_absent'))
            phases=np.where(d.mapped_t.between(0,T),np.minimum(20,np.floor(d.mapped_t/T*20)+1),-1)
            hit=np.isin(phases,selected)
            curves.append(dict(group=g,K=K,duration=T,selected=b,cells=len(selected),seconds=T*len(selected)/20,
               cue_hits=q.hit.sum(),n_cues=len(q),majority=int(q.groupby('run').hit.any().mean()>.5),
               dense_hits=hit.sum(),dense_n=len(d),strongest=int(hit[d.v_surface_ms.argmax()])))
    save(o,'peak_diagnostic',events);save(o,'fig4a_runs',runs);save(o,'fig4b_units',curves)
    a=pd.DataFrame(runs).groupby(['alignment','cue','group'])[['top1','top3']].median()
    a.to_csv(o/'fig4a_units.csv')
    a=a.groupby(['alignment','cue']).sum()
    a.to_csv(o/'fig4a.csv');print(a)
    b=pd.DataFrame(curves).groupby('K').sum(numeric_only=True)
    b['weighted']=b.seconds/b.duration;b['equal']=b.cells/(20*nat.group.nunique())
    b.to_csv(o/'fig4b.csv');print(b.to_string())
if __name__=='__main__':
    from pathlib import Path
    score(Path('.'))
