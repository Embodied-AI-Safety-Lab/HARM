from base import *
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest
M=['Peak','P95','Mass']
B='B2_Raw208FK'; S='B3_MuJoCoStabilized'; R='M1_PhysicsRidge'
NAMES={'descriptor':{B:'Direct FK',S:'MuJoCo',R:'HARM'},'local':{B:'HARM',S:'MuJoCo',R:'HARM + Regional Scaling','speed':'Speed Only'}}
def sets():
    r=read('split')
    t=sorted(r[r.role=='LOAO'].work.unique())
    h=sorted(r[r.role!='LOAO'].work.unique())
    assert not set(t)&set(h) and (len(t),len(h),r.run.nunique())==(32,29,178)
    return t,h
@lru_cache(None)
def calibration():
    train,test=sets()
    f=read('features').sort_values(['work','region'])
    reg=sorted(f.region.unique())
    assert reg[0]=='ALL' and f.region.tolist()==reg*61
    f=f.set_index('work').loc[train+test].reset_index()
    def x(k):return f[k].values.reshape(-1,14)
    raw=np.stack([x(k) for k in M],axis=-1)
    limbs=f.peak_region.str.replace('^(left_|right_)','',regex=True)
    X=np.stack([x('Peak'),x('P95'),np.log1p(x('acc')),np.log1p(x('jerk')),np.log1p(x('width')),x('Peak')**2,x('limit')]+
        [(limbs==r).values.reshape(-1,14) for r in sorted(set(a.split('_',1)[-1] for a in reg[1:]))],axis=-1)
    y=read('train_feedback').groupby(['work','region'])[M].median().values.reshape(-1,14,3)
    def predict(a,b):
        assert max(a)<len(train) and not set(a)&set(b)
        result={k:raw[b].copy() for k in (1,10,100,1000)}
        for sl in [slice(0,1),slice(1,None)]:
            u=X[a,sl].reshape(-1,X.shape[2]);mu=u.mean(0);sd=u.std(0).clip(1e-6)
            u=(u-mu)/sd
            v=(y[a,sl]-raw[a,sl]).reshape(-1,3)
            for k in result:
                w=np.linalg.solve(product(u.T,u)+k*np.eye(len(mu)),product(u.T,v-v.mean(0)))
                result[k][:,sl]=np.maximum(0,raw[b,sl]+v.mean(0)+product((X[b,sl]-mu)/sd,w))
        return result
    ix=np.arange(len(train))
    losses={k:0. for k in (1,10,100,1000)}
    folds=[]
    for j,va in enumerate(np.array_split(np.random.default_rng(20261213).permutation(ix),5)):
        tr=np.setdiff1d(ix,va)
        folds.extend(dict(work=train[i],validation_fold=j) for i in va)
        for k,p in predict(tr,va).items():
            err=abs(p-y[va])
            loss=err[:,:,0]+4*err[:,:,1]
            losses[k]+=float(np.sum(loss[:,0]+.25*loss[:,1:].mean(1)))
    alpha=min(losses,key=losses.get)
    te=np.arange(len(train),len(f)//14)
    fit=predict(ix,te)[alpha]
    sim=read('sim_descriptors').set_index('work').loc[test,M].values
    return test,reg,{R:fit[:,0],B:raw[te,0],S:sim},fit[:,:,0]/raw[te,:,0].clip(1e-8),losses,folds

def E1(o):
    test,reg,preds,scale,loss,folds=calibration()
    save(o,'training_folds',folds)
    truth=read('holdout_feedback').groupby('work')[M].median().loc[test].values
    rows=[];scores=[];summary={}
    for method,p in preds.items():
        for r in range(len(test)):
            rows.append(dict(work=test[r],method=method,name=NAMES['descriptor'][method],
                 **{k:p[r,i] for i,k in enumerate(M)},**{'executed_'+k:truth[r,i] for i,k in enumerate(M)}))
        er=p-truth
        for gr,sel in [('all',np.ones(len(p),bool)),('slow',preds[B][:,0]<4),('fast',preds[B][:,0]>=4)]:
            for j,k in enumerate(M):
                err=er[sel,j]
                scores.append(dict(method=method,group=gr,metric=k,n=len(err),MAE=abs(err).mean(),RMSE=np.sqrt(np.mean(err**2))))
        summary[method]=[float(v) for row in scores if row['group']=='all' and row['method']==method for v in (row['MAE'],row['RMSE'])]+[int((abs(er[:,0])<=.5).sum())]
    save(o,'predictions',rows);save(o,'metrics',scores)
    delta=abs(preds[R][:,0]-truth[:,0])-abs(preds[B][:,0]-truth[:,0])
    return dict(methods=summary,delta=delta.mean(),ci=interval(delta),alpha=min(loss,key=loss.get),cv=loss)

@lru_cache(None)
def pairs():
    x=read('source');z=read('execution')
    for d in [x,z]:
        assert not d.duplicated(['work','region','phase']+(['run'] if 'run' in d else [])).any()
        for p in ['P1','P2']:d[p]=grade(d,p,witness=True)
    return x,z

def decision(o,speed):
    x,z=pairs();tr,te=sets()
    out=[];s={}
    for p in (['speed'] if speed else ['P1','P2']):
        ref=(z.v>=4) if speed else (z[p]==3)
        run=ref.groupby([z.work,z.run]).any()
        miss=z.v.isna().groupby([z.work,z.run]).any()
        pred=((x.v>=4) if speed else (x[p]==3)).groupby(x.work).any()
        pred_u=(x.v.isna() if speed else (x[p]==4)).groupby(x.work).any()&~pred
        for rule in ['ANY','HALF']:
            cut=run.groupby(level=0).size()
            cut=(cut*0+1) if rule=='ANY' else (cut+1)//2
            y=run.groupby(level=0).sum()>=cut
            u=pred_u|(~y&((run|miss).groupby(level=0).sum()>=cut))
            raw=x.v.groupby(x.work).max()>=4
            out.extend(dict(work=a,policy=p,rule=rule,target=y[a],prediction=pred[a],unknown=u[a],speed=raw[a]) for a in y.index)
            for tag,keys in [('all',tr+te),('test',te),('train',tr)]:
                sel=y.loc[keys];h=pred.loc[keys];m=u.loc[keys]
                row=matrix(sel,h)
                row.update(U=int(m.sum()),strict=matrix(sel[~m],h[~m]))
                if not speed:
                    b=raw.loc[keys]
                    delta=(h==sel).astype(int)-(b==sel).astype(int)
                    v=delta[delta!=0]
                    row.update(speed_only=matrix(sel,b),accuracy_delta=delta.mean(),ci=interval(delta),
                               p=binomtest(int((v>0).sum()),len(v)).pvalue if len(v) else None)
                s[p+'_'+rule+'_'+tag]=row
    save(o,'decisions',out)
    return s
def E2(o):return decision(o,True)
def E4(o):return decision(o,False)

def match(c,g):
    dist=np.abs(g.mapped_s.values[:,None]-c.t.values)
    ok=(dist<=.200000001)&(np.asarray(g.region)[:,None]==np.asarray(c.region))
    i,j=linear_sum_assignment(np.where(ok,dist,1000))
    return ok.any(1),int(ok[i,j].sum()),ok
def local(o):
    x,z=pairs();train,test=sets()
    ids,reg,_,gain,_,_=calibration()
    ratios=pd.DataFrame(gain,index=ids,columns=reg).rename_axis('work').reset_index().melt('work',var_name='region',value_name='ratio')
    scaled=x.merge(ratios,on=['work','region'],validate='m:1')
    scaled['v']*=scaled.ratio
    rows=[];events=[];ans={}
    for m,d in [(B,x),(S,read('simulation')),(R,scaled)]:
        for p in ['P1','P2']:
            d[p]=grade(d,p,witness=True)
            for a,c in d.groupby('work'):
                sel=c[c[p]==3];fb=z[(z.work==a)&(z[p]==3)]
                hits=uniq=0
                for run,g in fb.groupby('run'):
                    h,n,ok=match(sel,g);hits+=h.sum();uniq+=n
                    for i,r in enumerate(g.itertuples()):
                        support=c[(c.region==r.region)&((c.t-r.mapped_s).abs()<=.200000001)]
                        status='hit' if h[i] else 'no_local_candidate' if support.empty else 'unknown' if (support[p]==4).all() else 'below'
                        events.append(dict(method=m,policy=p,work=a,run=run,region=r.region,phase=r.phase,mapped_s=r.mapped_s,status=status,
                            reference=getattr(r,p+'_id'),candidates='|'.join(map(str,sel.phase.values[ok[i]]))))
                rows.append(dict(work=a,test=a in test,policy=p,method=m,name=NAMES['local'][m],hit=hits,unique=uniq,n=len(fb),
                    predicted=bool(len(sel)),other=bool(len(sel) and len(fb) and not hits)))
    save(o,'matched',rows);save(o,'references',events)
    table=pd.DataFrame(rows)
    for (m,p),t in table.groupby(['method','policy']):
        for tag,f in [('test',t[t.test]),('all',t)]:
            if len(f)==(29 if tag=='test' else 61):
                ans[m+'_'+p+'_'+tag]=[int(f[k].sum()) for k in ['hit','unique','n','other']]
    return ans

def budget(o):
    x,z=pairs();plans=read('plan');dense=read('dense')
    rows=[]
    for a,g in plans.groupby('work'):
        n=len(g);T=g.end.max()
        rank=np.argsort(np.rint(g.sort_values('rank').start.values*n/T).astype(int))+1
        def slot(t):
            t=np.asarray(t)
            i=np.searchsorted(np.linspace(0,T,n+1),t,side='right')-1
            return np.where((t>=0)&(t<=T),rank[i.clip(0,n-1)],n+1)
        d=slot(dense.loc[(dense.work==a)&(dense.v>=1.5),'mapped_t'])
        u=x[x.work==a];paid=slot(u.t)
        for p in ['P1','P2']:
            w=z[(z.work==a)&(z[p]==3)]
            kept=slot(w.mapped_s)
            ok=(np.abs(w.mapped_s.values[:,None]-u.t.values)<=.200000001)&(np.asarray(w.region)[:,None]==np.asarray(u.region))&(u[p].values==3)
            first=np.where(ok,paid,n+1).min(1)
            for cap in sorted([.269,35/74]+[i/20 for i in range(21)]):
                k=int(np.floor(n*cap+1e-9))
                rows.append(dict(work=a,policy=p,cap=cap,seconds=T*k/n,region_s=13*T*k/n,dense_n=len(d),dense_hit=sum(d<=k),
                  refs=len(w),retained=sum(kept<=k),graded=sum((kept<=k)&(first<=k))))
    save(o,'budget',rows)
    t=pd.DataFrame(rows).groupby(['policy','cap']).sum(numeric_only=True)
    t.to_csv(o/'curve.csv')
    return [list(t.loc['P1',cap][['seconds','dense_hit','retained','graded']].astype(float))+list(t.loc['P2',cap][['retained','graded']].astype(float)) for cap in [.269,35/74,1.]]
def video(o):
    from vision import predict
    orders=predict()
    save(o,'rankings',[dict(group=k,order=json.dumps(v)) for k,v in orders.items()])
    x=read('video_targets')
    x['P1']=grade(x)
    rows=[]
    for i,g in x.groupby('group'):
        g=g.sort_values('index15')
        pred=orders[i][:3]
        j=np.argmax(g.v.values)
        hit=any(k//20==j//20 and abs(k-j)<=2 for k in pred)
        rows.append(dict(group=i,available=bool(pred),high=g.v.max()>=1.5,hit=hit,T3=sum(g.P1==3),kept=sum(g.P1.values[pred]==3)))
    save(o,'video',rows)
    tab=pd.DataFrame(rows)
    return dict(tab.sum(numeric_only=True).drop('group').astype(int).to_dict(),high_hit=int((tab.high&tab.hit).sum()),high_abstain=int((tab.high&~tab.available).sum()))
def E3(o):
    c=read('controlled')
    assert (c.hits<=c.targets).all()
    count=c.groupby('method')[['targets','hits']].sum()
    save(o,'controlled_summary',count.reset_index())
    return dict(local=local(o),budget=budget(o),video=video(o),controlled=count.hits.to_dict())
def pruning(o):
    x,z=pairs();tr,te=sets();rows=[]
    ks=[1,3,5,10,20,50,100,130,200,260]
    for a in te:
        u=x[x.work==a].sort_values(['region','phase'])
        g=z[(z.work==a)&(z.P1==3)]
        legal=match(u,g)[2]&(u.P1.values==3)
        ranks=[u.v.rank(ascending=False,method='first').values]
        ranks.extend(np.random.default_rng([20261219+i,int(a[1:])]).permutation(260)+1 for i in range(100))
        first=np.where(legal[None,:,:],np.asarray(ranks)[:,None,:],261).min(axis=2)
        for k in ks:
            hits=(first<=k).sum(1)
            rows.append(dict(work=a,K=k,n=len(g),hit=hits[0],random_mean=hits[1:].mean()))
    save(o,'pruning',rows)
    out=[]
    for k,g in pd.DataFrame(rows).groupby('K'):
        out.append(dict(K=k,n=g.n.sum(),hits=g.hit.sum(),random_mean=g.random_mean.sum(),delta_lo_hi=interval(g.hit-g.random_mean,g.n)))
    save(o,'pruning_summary',out)
    return [int(r['hits']) for r in out]
