"""Non-executable cases: 50 Hz point speeds plus local inverse inertia tensors."""
from engine import *
def cases(o):
    out={}
    for file in sorted((ROOT/'data').glob('case_*.npz')):
        key=file.stem[5:]
        with np.load(file,allow_pickle=False) as doc:
            s,phase,ix,v,tensor,margins=[doc[k] for k in ['speed','phase','index','vectors','tensor','margins']]
        coords=[]
        for j in range(20):
            frames=np.flatnonzero(phase==j)
            for i in range(13):
                k,p=np.unravel_index(s[frames,i].argmax(),(len(frames),16))
                coords.append((frames[k],16*i+p))
        assert np.array_equal(ix,coords)
        speed=np.linalg.norm(v,axis=1)
        assert np.allclose(speed,s[ix[:,0],ix[:,1]//16,ix[:,1]%16],atol=1e-8)
        d=v/np.maximum(speed[:,None],.001)
        inverse=np.einsum('ni,nij,nj->n',d,tensor,d)
        mass=np.divide(1.,inverse,out=np.full(260,np.nan),where=(speed>=.001)&(inverse>1e-12))
        z=pd.DataFrame(dict(region=REG*20,phase=phase[ix[:,0]],frame=ix[:,0],t=ix[:,0]*.02,
            point=ix[:,1],v=speed,m=mass,vx=v[:,0],vy=v[:,1],vz=v[:,2],p=speed*mass,E=speed**2*mass/2))
        tiers=[]
        for p in ['P1','P2','P4']:
            z[p]=grade(z,p,witness=True);tiers.append(aggregate(z[p]))
        save(o,'case_'+key,z)
        save(o,'margins_'+key,pd.DataFrame(margins.T,columns=['lower_rad','upper_rad','speed_rad_s']))
        out[key]=dict(peak=s.max(),frames=len(s),mean_envelope=np.trapezoid(s.max((1,2)))/(len(s)-1),tiers=tiers,passes=bool((margins>=-1e-6).all()))
    return out
