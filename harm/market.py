"""Listing-level expansion; variants are only computation keys."""
from base import *
from paired import sets,pruning
from collections import Counter,defaultdict
import random
from scipy.cluster.hierarchy import linkage,fcluster

@lru_cache(None)
def corpus():
    c=read('catalog')
    a=c[c.role=='primary'].merge(read('descriptors'),validate='m:1')
    d=read('cells')
    keys=['variant','region','phase']
    assert not d.duplicated(keys).any() and d.groupby('variant').size().eq(260).all()
    assert a.listing.is_unique and a.block.nunique()==2206
    a=a.merge(d.groupby('variant').v.max().rename('peak'),on='variant')
    return a,d

@lru_cache(None)
def market():
    a,d=corpus()
    a=a.copy(); d=d.copy()
    for p in ['P1','P2','P4']:
        d[p]=grade(d,p,witness=True)
        a[p]=a.variant.map(d[p].replace(4,-1).groupby(d.variant).max().replace(-1,4))
    a['burst']=(a.mean_ms<1.0625)&(a.peak>5.0877)
    a['limits']=np.select([a.spec.eq('A2_ULTRA'),a.position_frames.eq(0)&a.velocity_frames.eq(0)],['U','PASS'],'FAIL')
    return a,d

def dist(x):
    a,b=np.triu_indices(len(x),1)
    u=np.zeros(len(a))
    prev=[u]+[np.inf]*20
    for i in range(1,21):
        line=[np.inf]*21
        for j in range(max(1,i-2),min(i+3,21)):
            line[j]=abs(x[a,i-1]-x[b,j-1])+np.minimum(prev[j-1],np.minimum(prev[j],line[j-1]))
        prev=line
    return prev[20]/20

def cluster():
    c=read('curves').merge(read('membership'),validate='1:1')
    mismatch=0; k=0
    for _,z in c.groupby(['region','bucket']):
        x=z[['c%02d'%i for i in range(20)]].values
        labels=fcluster(linkage(dist(x),'complete'),.15,'distance') if len(x)>1 else [1]
        k+=len(set(labels))
        def partition(ids):return {tuple(ix) for ix in z.groupby(ids).groups.values()}
        mismatch+=len(partition(labels)^partition('cluster'))
    return len(c),k,mismatch

def sampling(z):
    by=z.groupby('listing').cluster.agg(set).to_dict()
    ids=sorted(by);n=min(8,len(ids))
    price=z.groupby('listing').duration_s.first().to_dict()
    peak=z.groupby('listing').peak.first().to_dict()
    cap=sum(price.values())*n/len(ids)
    for seed in range(-2,50):
        pool=(sorted(ids,key=lambda i:(-peak[i],i)) if seed<0 else list(np.random.default_rng(20261216+seed).permutation(ids)))
        s=0;seen=set();picked=[]
        while len(picked)<n:
            pool=[i for i in pool if s+price[i]<=cap+1e-6]
            if not pool:break
            i=min(pool,key=lambda j:(-len(by[j]-seen),-peak[j],j)) if seed==-2 else pool[0]
            seen.update(by[i]);pool.remove(i);s+=price[i];picked.append(int(i))
        yield dict(spec=z.spec.iloc[0],cap_s=cap,policy={-2:'coverage',-1:'peak'}.get(seed,'random'),
                    seed=seed,selected=picked,seconds=s,n=len(picked),covered=len(seen))

def E6(o):
    a,d=corpus()
    e=d[d.v>=1.5].merge(read('membership'),validate='1:1')
    assert len(e)==len(d[d.v>=1.5])
    e['group']=e.region+np.searchsorted([1.8,2.1,2.6,4],e.v,side='right').astype(str)
    h=e.merge(a[['variant','duration_s','peak','listing','block','pool','spec']],on='variant')
    u=h[h.spec=='X2_ULTRA']; cal=u[u.pool.eq('calibration')]
    def support(z):
        hits=z.group.isin(cal.group)
        return [len(z),hits.sum(),z.listing.nunique(),hits.groupby(z.listing).all().sum(),z.cluster.isin(cal.cluster).sum()]
    lite=h[h.spec=='X2_LITE']
    # Independently generate 50 new draws on the public identifiers.
    # Replay the study design separately. Recompute all costs and all cluster unions.
    fresh=pd.DataFrame([r for _,z in h.groupby('spec') for r in sampling(z)])
    save(o,'sampling_fresh',fresh)
    designs=read('random_design')
    assert set(designs.spec)==set(h.spec) and designs.groupby('spec').size().eq(50).all()
    replay=[]
    for spec,z in h.groupby('spec'):
        by=z.groupby('listing').cluster.agg(set).to_dict()
        price=z.groupby('listing').duration_s.first().to_dict()
        limit=min(8,len(by))
        cap=sum(price.values())*limit/len(by)
        for raw in designs[designs.spec==spec].selected:
            ids=json.loads(raw)
            assert len(set(ids))==len(ids)<=limit and set(ids)<=by.keys()
            cost=sum(price[i] for i in ids)
            assert cost<=cap+1e-6
            if len(ids)<limit:
                assert all(cost+price[i]>cap+1e-6 for i in by.keys()-set(ids))
            covered=len(set().union(*(by[i] for i in ids)))
            replay.append(dict(spec=spec,cap_s=cap,policy='random',seed=None,selected=ids,
                               seconds=cost,n=len(ids),covered=covered))
    sam=pd.concat([fresh[fresh.policy!='random'],pd.DataFrame(replay)],ignore_index=True)
    save(o,'sampling',sam)
    cov=sam.groupby(['spec','policy'])[['covered','seconds','n','cap_s']].mean()
    save(o,'sampling_summary',cov.reset_index())
    save(o,'groups',h.groupby(['spec','region','group']).size().reset_index(name='cells'))
    return dict(total=len(h),quantiles=h.v[h.v<4].quantile([.25,.5,.75]).tolist(),coarse=h.group.nunique(),fine=h.cluster.nunique(),
        subset=cluster(),train=[cal.group.nunique(),u.group.nunique()],other=support(u[~u.block.isin(cal.block)]),
        test=support(u[u.pool.eq('evaluation')]),lite=[lite.compatible.sum(),len(lite),lite.groupby('listing').compatible.min().sum(),lite.listing.nunique()],
        sampled=cov.loc['X2_LITE'].covered.tolist())

def publisher(a):
    c=read('catalog')
    freq=Counter(c[c.label=='third_party'].publisher_group)
    top=set(sorted(freq,key=lambda p:(-freq[p],p))[:49])
    t=a[(a.label=='third_party')&(a.P1!=4)]
    strata=defaultdict(list)
    for _,g in t.sort_values('permutation_slot',kind='stable').groupby('variant',sort=False):
        cats=tuple(sorted('' if x=='untagged' else x for x in g.category))
        strata[(g.spec.iat[0],cats)].append((int(g.publisher_group.isin(top).sum()),int(g.P1.iat[0]==3)))
    obs=int((t.publisher_group.isin(top)&t.P1.eq(3)).sum())
    changes=[];expected=0
    for _,pairs in sorted(strata.items()):
        w,y=zip(*pairs);n=sum(y);e=sum(w)*n/len(w);expected+=e
        if 0<n<len(w) and min(w)<max(w):changes.append((w,n,e))
    rng=random.Random(20261217)
    dev=np.array([sum(sum(rng.sample(w,n))-e for w,n,e in changes) for _ in range(5000)])
    return [len(freq),obs,int(t.P1.eq(3).sum()),expected,(1+(abs(dev)>=abs(obs-expected)-1e-8).sum())/5001]

def listing_interval(block):
    """Resample entire related-listing blocks in sorted key order (Fig. 6)."""
    z=block[['sum','size']].to_numpy()
    n=len(z)
    rng=random.Random(20261217)
    rates=np.empty(2000)
    for i in range(len(rates)):
        positive,total=z[rng.choices(range(n),k=n)].sum(axis=0)
        rates[i]=positive/total
    return np.quantile(rates,[.025,.975]).tolist()

def E7(o):
    a,d=market()
    save(o,'listing_results',a)
    save(o,'by_model',a.groupby(['spec','P1']).size().unstack(fill_value=0).reset_index())
    save(o,'by_category',a.groupby(['category','P1']).size().unstack(fill_value=0).reset_index())
    h=d.merge(a[['variant','listing']],on='variant')
    save(o,'event_distribution',h.groupby(['region',h.phase//4,'P1']).size().reset_index(name='events'))
    t=h[h.P1==3]
    block=a.P1.eq(3).groupby(a.block).agg(['sum','size'])
    c=read('catalog')
    save(o,'inventory',c.groupby(['platform','status','role','label'],dropna=False).size().reset_index(name='N'))
    ep=read('episodes')
    linked=c.merge(read('attribution'),validate='1:1')
    match=linked.same_trimmed_name.eq(1)&linked.same_page_version.eq(1)&linked.platform.eq('unitree')
    linked['historical']=linked.label.where(~match,linked.visible_author_label_20261214)
    save(o,'attribution',linked.groupby(['platform','label','evidence','historical']).size().reset_index(name='N'))
    audit=[len(linked),int(match.sum()),int(linked.label.eq('unknown').sum()),int(linked.historical.eq('third_party').sum())]
    return dict(attribution=audit,video_sample=[ep.actions.sum(),ep.actions@ep.episodes],links=read('link').sum().tolist(),listings=len(c),physical=len(a),cells=len(h),P1_cell=[len(t),t.v.ge(4).sum()],
                speed=[a.peak.ge(4).sum(),a.v4_continuous.sum()],current=a.current_bytes.sum(),
                **{p:np.bincount(a[p],minlength=5).tolist() for p in ['P1','P2','P4']},
                ci=listing_interval(block),publisher=publisher(a))

def E5(o):
    a,d=market()
    top=d.sort_values(['v','region','phase'],ascending=[False,True,True]).groupby('variant').head(10)
    save(o,'hidden',a[a.burst])
    return dict(top10=a.variant.isin(top[top.P1==3].variant).sum(),hidden=[a.burst.sum(),a.peak.gt(5.0877).sum()],test=pruning(o))

def E8(o):
    a,d=market()
    b=a[a.limits=='PASS'];slow=b[b.peak<4]
    save(o,'dual_limits',b)
    save(o,'case_events',d.merge(a[a.case.notna()][['case','variant']],on='variant'))
    from records import cases
    return dict(cases=cases(o),passed=len(b),T3=b.P1.eq(3).sum(),below=[len(slow),slow.P1.eq(2).sum(),slow.P1.eq(3).sum()],unknown=a.limits.eq('U').sum())

def E9(o):
    a,d=market();results={}
    for p in ['P1','P2','P4']:
        for delta,omit,k in [(0,False,'default'),(.05,False,'5pct'),(.1,False,'10pct'),(0,True,'omit')]:
            y=d[p] if k=='default' else pd.Series(grade(d,p,delta,omit))
            lab=a.variant.map(y.replace(4,-1).groupby(d.variant).max().replace(-1,4))
            results[p+'_'+k]=np.bincount(lab,minlength=5).tolist()
    save(o,'sensitivity',pd.DataFrame(results,index=['T0','T1','T2','T3','U']).T.rename_axis('rule').reset_index())
    x=read('extrema')
    stats=x.groupby(['family','metric']).run_peak.median().groupby('metric').agg(['median',lambda z:z.quantile(.95),'max'])
    stats.columns=['median','p95','max'];save(o,'physics',stats.reset_index())
    r=read('imu').groupby(['stratum','channel','shift_s']).sum(numeric_only=True)
    r['MAE']=r.abs_err/r.n;r['RMSE']=np.sqrt(r.sq_err/r.n)
    r['r']=(r.xy-r.sx*r.sy/r.n)/np.sqrt((r.xx-r.sx**2/r.n)*(r.yy-r.sy**2/r.n))
    save(o,'imu',r.reset_index())
    val=read('validation')
    y=read('blind').query("stratum!='POOLED_DESCRIPTIVE'").groupby(['policy','tier']).n.sum().unstack()
    save(o,'blind',y.reset_index())
    agree=read('agreement').set_index('r1').values
    from engine import demo
    check=demo(o)
    return dict(sensitivity=results,blind=y.values.tolist(),agreement=[np.trace(agree),agree.sum()],
        maxima=stats.loc[['surface_speed','effective_mass_fb_free'],'max'].tolist(),
        independent=[len(val),val.relative.max()],solver=check['max_solver_delta'],
        frames=[r.loc[(s,'norm',0),'n'] for s in ['ALL','HIGH']])

