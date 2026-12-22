from base import *
from dynamics import FloatingBaseDynamics,directional_inertia
import xml.etree.ElementTree as ET
REG=sorted(['torso']+[s+'_'+p for s in ['left','right'] for p in ['hand','foot','thigh','shin','upper_arm','forearm']])
def audit(model,trajectory,export=None):
    start=time.perf_counter()
    spec=json.loads(Path(model).read_text())
    u=Path(model).parent/spec['urdf']
    tree=ET.parse(u)
    joints={j.get('name'):j.find('limit') for j in tree.findall('joint') if j.get('type')!='fixed'}
    d=trajectory if isinstance(trajectory,pd.DataFrame) else pd.read_csv(trajectory,float_precision='round_trip')
    names=spec['order']
    if list(d)!=['seconds']+names or set(names)!=set(joints) or len(names)!=len(joints) or not names:raise ValueError('Wrong joint layout')
    links={x.get('name') for x in tree.findall('link')}
    if 'pelvis' not in links or any(x.get('type') not in ('revolute','fixed') for x in tree.findall('joint')):
        raise ValueError('Requires a pelvis root and fixed or bounded revolute joints')
    if any(x.find('inertial/inertia') is None or float(x.find('inertial/mass').get('value'))<=0 for x in tree.findall('link')):
        raise ValueError('Incomplete inertial model')
    t=d.seconds.to_numpy();t=t-t[0]
    if not np.isfinite(d.values).all() or (np.diff(t)<=0).any() or t[-1]<.4:raise ValueError('Need finite, strictly timed data >=0.40 s')
    g=np.arange(int(t[-1]/.02)+1)*.02
    q=np.stack([np.interp(g,t,d[k]) for k in names],axis=1)
    dq=(np.stack([np.interp(g,t,v) for v in d.attrs['dq'].T],axis=1)
        if 'dq' in d.attrs else np.gradient(q,g,axis=0,edge_order=2))
    dyn=FloatingBaseDynamics(u,names)
    vmax=np.array([float(joints[n].get('velocity')) for n in names])
    pts=spec['points']
    if [p[0] for p in pts]!=[r for r in REG for _ in range(16)] or dyn.unobserved_joints:raise ValueError('Invalid surface/model contract')
    links=[p[1] for p in pts];local=np.array([p[2:] for p in pts])
    io=time.perf_counter()-start
    tic=time.perf_counter();vectors=[]
    for j in range(0,len(g),64):
        ix=slice(j,j+64)
        _,J,_=dyn.points(dyn.state(q[ix]),links,local)
        vectors.append(np.einsum('fpij,fj->fpi',J[:,:,:,6:],dq[ix]))
    vec=np.vstack(vectors);speed=np.linalg.norm(vec,axis=-1).reshape(len(g),13,16)
    rows=[]
    bins=np.minimum(19,(20*g/g[-1]).astype(int))
    for b in range(20):
        frames=np.flatnonzero(bins==b)
        for i,r in enumerate(REG):
            a,l=np.unravel_index(speed[frames,i].argmax(),(len(frames),16))
            f=frames[a];p=i*16+l
            rows.append((r,b,f,p,g[f],speed[f,i,l],*vec[f,p]))
    z=pd.DataFrame(rows,columns='region phase frame point t v vx vy vz'.split())
    fk=time.perf_counter()-tic;tic=time.perf_counter()
    mass=[];fixed=[];support=[];damped=[];err=[];mobil=[]
    for j in range(0,len(z),20):
        part=z.iloc[j:j+20];s=dyn.state(q[part.frame])
        M,inv,contacts=dyn.mobilities(s)
        pid=part.point.to_numpy()
        _,J,_=dyn.points(s,[links[i] for i in pid],local[pid])
        J=J[np.arange(len(pid)),np.arange(len(pid))][:,None]
        v=part[['vx','vy','vz']].values[:,None]
        if export is not None:
            mobil.extend(product(product(J[:,0],inv['fb_free']),J[:,0].transpose(0,2,1)))
        for key,out in [('fb_free',mass),('fixed',fixed),('fb_stance',support)]:
            val,_,c=directional_inertia(J[...,6:] if key=='fixed' else J,inv[key],v)
            out.extend(val.ravel())
        from dynamics import constrained_inverse
        damped.extend(directional_inertia(J,constrained_inverse(inv['fb_free'],contacts,1e-4),v)[0].ravel())
        a=directional_inertia(J,inv['fb_free'],v)
        b=a[2].swapaxes(1,2)
        err.extend(abs(np.sum(b*np.linalg.solve(M,b),axis=1).ravel()-a[1].ravel()))
    z['m']=mass;z['fixed']=fixed;z['support']=support;z['support_1e4']=damped
    z['p']=z.v*z.m;z['E']=.5*z.v*z.p
    mass_time=time.perf_counter()-tic;tic=time.perf_counter()
    for p in ['P1','P2','P4']:z[p]=grade(z,p,witness=True)
    out=dict(frames=len(g),peak=z.v.max(),max_solver_delta=max(err),read_s=io,fk_s=fk,mass_s=mass_time,
             grade_s=time.perf_counter()-tic,**{k:aggregate(z[k]) for k in ('P1','P2','P4')})
    limits=pd.DataFrame(dict(joint=names,minimum=q.min(0),maximum=q.max(0),lower=dyn.lower,upper=dyn.upper,
                angular_peak=np.abs(dq).max(0),limit=vmax))
    out['joint_pass']=bool(((q>=dyn.lower-1e-6)&(q<=dyn.upper+1e-6)&(np.abs(dq)<=vmax+1e-6)).all())
    if export is not None:
        np.savez_compressed(export, speed=speed, phase=bins, tensor=mobil, index=z[['frame','point']].values,
            vectors=z[['vx','vy','vz']].values, margins=np.stack([q.min(0)-dyn.lower,dyn.upper-q.max(0),vmax-np.abs(dq).max(0)]))
    return out,z,limits
def demo(o,model=None,trajectory=None):
    a,z,l=audit(model or ROOT/'models/example.json',trajectory or ROOT/'examples/demo.csv')
    save(o,'events',z);save(o,'limits',l)
    return a
