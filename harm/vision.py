"""Inference from pose-derived motion features only. The confidence filter precedes this cache."""
from base import *
def features(z):
    out=[]
    for c in ['sweep','trans']:
        x=z[c].values.reshape(-1,13,20)
        mask=np.isfinite(x)
        a=np.nan_to_num(x)
        a/=np.maximum(a.max((1,2),keepdims=True),1e-12)
        def smooth(v):
            p=np.pad(v.astype(float),((0,0),(0,0),(1,1)))
            return 2*v+p[:,:,:-2]+p[:,:,2:]
        s=smooth(a)/np.maximum(smooth(mask),1)
        b=a.max(2,keepdims=True)
        out.extend([a,s,a-s,a/(.05+b),s/(.05+a.max(1,keepdims=True)),
                    np.broadcast_to(b,a.shape),np.broadcast_to(a.sum(2,keepdims=True)/mask.sum(2,keepdims=True).clip(min=1),a.shape)])
    return np.column_stack([u.ravel() for u in out]+[z.visible.fillna(0),*pd.get_dummies(z.region,dtype=float).values.T])
def inputs():
    z=read('vision')
    assert z.groupby('family').fold.nunique().max()==1
    ok=z.available&(z.visible>=.5)&(z.frames>=3)&z.tracked
    z.loc[~ok,['sweep','trans']]=np.nan
    return z,features(z),ok&z.sweep.notna()&z.trans.notna()
def order(s):
    s=s.copy();out=[]
    for _ in range(26):
        if not np.isfinite(s).any():break
        j=np.nanargmax(s);out.append(int(j))
        s.reshape(13,20)[j//20,max(j%20-2,0):j%20+3]=np.nan
        s.reshape(13,20)[j//20]*=.83
        s.reshape(13,20)[:,j%20]*=.90
    return out
def predict():
    z,x,valid=inputs()
    models=json.loads((ROOT/'configs/vision.json').read_text())
    pr=np.full(len(z),np.nan)
    for fold,(base,trees) in enumerate(models):
        mask=(z.fold==fold)&valid
        a=x[mask];score=np.full(len(a),base)
        for tree in trees:
            def step(i,ix):
                col,cut,left,right,v=tree[i]
                if left==0:
                    score[ix]+=v
                else:
                    sel=a[ix,col]<=cut
                    step(left,ix[sel]);step(right,ix[~sel])
            step(0,np.arange(len(a)))
        pr[mask]=1/(1+np.exp(-score))
    return {k:order(pr[g.index]) for k,g in z.groupby('group')}
