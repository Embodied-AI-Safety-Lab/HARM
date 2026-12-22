"""Analytic point-Jacobian fixture; not a vendor robot."""
import numpy as np
from dynamics import directional_inertia,rotation,constrained_inverse
from base import save

def score(o):
    rows=[]
    for angle in [0.,.4,1.25]:
        R=rotation([0,0,1],np.array([angle]))[0]
        # Translating root (2 kg each axis), one hinge (.25 kg m^2) and .5 m arm.
        J=np.column_stack([np.eye(3),R[:,1]*.5])[None,None]
        inv=np.diag([.5,.5,.5,4.])[None]
        for axis in [0,1]:
            for speed in [0.,.0005,1.,2.]:
                vel=R[:,axis][None,None]*speed
                for kind,I,j in [('free',inv,J),('fixed',inv[:,3:,3:],J[:,:,:,3:]),
                                ('stance',constrained_inverse(inv,np.eye(3,4)[None],1e-6),J)]:
                    mass,_,c=directional_inertia(j,I,vel)
                    mobility=dict(free=.5,fixed=0.,stance=.5e-6/(.5+1e-6))[kind]+axis
                    expected=1/mobility if speed>=.001 and mobility else np.nan
                    assert np.isclose(mass.item(),expected,atol=1e-6,rtol=1e-9,equal_nan=True)
                    rows.append(dict(angle=angle,axis=axis,speed=speed,kind=kind,mass=mass.item(),
                                     expected=expected,projected_jacobian=c.ravel().tolist()))
    save(o,'analytic',rows)

