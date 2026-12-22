"""Vectorized URDF rigid-body inertia and constrained directional mobility.

Generalized velocity order: world-frame root linear velocity, root angular
velocity, observed joint velocities. Inertias include all reachable URDF links;
unobserved movable joints are locked at zero and explicitly listed. This is
kinetic-energy/Jacobian assembly (algebraically equivalent to CRBA), not a
controller or a physical contact estimator. No hardware dependencies.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from products import product, symmetric_pinv


def skew(v):
    v = np.asarray(v)
    out = np.zeros(v.shape[:-1] + (3, 3))
    out[..., 0, 1], out[..., 0, 2] = -v[..., 2], v[..., 1]
    out[..., 1, 0], out[..., 1, 2] = v[..., 2], -v[..., 0]
    out[..., 2, 0], out[..., 2, 1] = -v[..., 1], v[..., 0]
    return out


def xyz(value):
    return np.array([float(x) for x in (value or '0 0 0').split()])


def rotation(axis, angles):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    k = skew(axis)
    a = np.asarray(angles)[..., None, None]
    return np.eye(3) + np.sin(a)*k + (1-np.cos(a))*(product(k,k))


def origin(element):
    o = element.find('origin')
    if o is None:
        return np.eye(3), np.zeros(3)
    r, p, y = xyz(o.get('rpy'))
    R = product(product(rotation([0,0,1], y),rotation([0,1,0], p)),rotation([1,0,0], r))
    return R, xyz(o.get('xyz'))


def constrained_inverse(inverse_mass, contact_jacobian, damping=1e-6):
    """A = M^-1 - M^-1 Js.T (Js M^-1 Js.T + lambda I)^-1 Js M^-1."""
    if contact_jacobian.shape[-2] == 0:
        return inverse_mass.copy()
    b = product(contact_jacobian, inverse_mass)
    s = product(b, np.swapaxes(contact_jacobian, -1, -2))
    s = s + damping*np.eye(s.shape[-1])
    answer = inverse_mass - product(np.swapaxes(b, -1, -2), np.linalg.solve(s, b))
    return (answer + np.swapaxes(answer, -1, -2))*.5


def inverse_spd(matrix):
    try:
        return np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        return symmetric_pinv(matrix)


def directional_inertia(jacobian, inverse_mass, direction, minimum_norm=1e-3):
    norm = np.linalg.norm(direction, axis=-1)
    unit = direction / np.maximum(norm[..., None], minimum_norm)
    covector = np.einsum('fpki,fpk->fpi', jacobian, unit)
    inverse = np.sum((product(covector, inverse_mass))*covector, axis=-1)
    value = np.full(norm.shape, np.nan)
    np.divide(1., inverse, out=value, where=(norm >= minimum_norm)&(inverse > 1e-12))
    return value, inverse, covector


class FloatingBaseDynamics:
    def __init__(self, urdf_path: str | Path, observed_names, root_link='pelvis'):
        xml = ET.parse(urdf_path).getroot()
        self.names = list(observed_names)
        self.index = {x:i for i,x in enumerate(self.names)}
        self.n = len(self.names)
        self.root = root_link
        self.links = {x.get('name'):x for x in xml.findall('link')}
        if self.root not in self.links:
            self.root = 'base_link'
        pending = []
        self.parent = {}
        self.lower, self.upper = np.full(self.n,-np.inf), np.full(self.n,np.inf)
        for e in xml.findall('joint'):
            R,p = origin(e)
            a = e.find('axis')
            j = dict(name=e.get('name'), kind=e.get('type'), parent=e.find('parent').get('link'),
                     child=e.find('child').get('link'), R=R, p=p,
                     axis=xyz(a.get('xyz') if a is not None else '0 0 1'))
            self.parent[j['child']] = j
            pending.append(j)
            lim=e.find('limit')
            if j['name'] in self.index and lim is not None:
                k=self.index[j['name']]
                self.lower[k],self.upper[k]=float(lim.get('lower','-inf')),float(lim.get('upper','inf'))
        # A zero fixed parent edge is equivalent to the chosen root coordinate.
        roots={self.root}
        self.joints=[]
        while True:
            chosen=[j for j in pending if j['parent'] in roots]
            if not chosen: break
            for j in chosen:
                self.joints.append(j);roots.add(j['child']);pending.remove(j)
        self.unobserved_joints=[j['name'] for j in self.joints if j['kind'] not in ('fixed','floating') and j['name'] not in self.index]
        self.inertials=[]
        self.ancestor={self.root:[]}
        for j in self.joints:
            self.ancestor[j['child']] = self.ancestor[j['parent']] + ([self.index[j['name']]] if j['name'] in self.index else [])
        self.total_urdf_mass=0.
        for name,e in self.links.items():
            it=e.find('inertial')
            if it is None or it.find('mass') is None: continue
            mass=float(it.find('mass').get('value'));self.total_urdf_mass+=mass
            if name not in roots or it.find('inertia') is None: continue
            R,p=origin(it);a=it.find('inertia').attrib
            I=np.array([[float(a['ixx']),float(a['ixy']),float(a['ixz'])],
                        [float(a['ixy']),float(a['iyy']),float(a['iyz'])],
                        [float(a['ixz']),float(a['iyz']),float(a['izz'])]])
            self.inertials.append(dict(link=name,mass=mass,R=R,p=p,I=I))
        self.total_mass=sum(x['mass'] for x in self.inertials)

    def state(self, q):
        q=np.atleast_2d(np.asarray(q,float));f=len(q)
        frames={self.root:(np.broadcast_to(np.eye(3),(f,3,3)).copy(),np.zeros((f,3)))}
        positions=np.zeros((f,self.n,3));axes=np.zeros_like(positions)
        for j in self.joints:
            R0,p0=frames[j['parent']]
            R=product(R0,j['R']);p=p0+np.einsum('fij,j->fi',R0,j['p'])
            if j['name'] in self.index:
                k=self.index[j['name']];positions[:,k]=p;axes[:,k]=np.einsum('fij,j->fi',R,j['axis'])
                value=q[:,k]
            else: value=np.zeros(f)
            if j['kind'] in ('revolute','continuous'): R=product(R,rotation(j['axis'],value))
            elif j['kind']=='prismatic': p=p+np.einsum('fij,j->fi',R,j['axis'])*value[:,None]
            frames[j['child']]=(R,p)
        return frames,positions,axes

    def points(self,state,links,local):
        frames,joint_p,axis=state;f=len(joint_p);pcount=len(links)
        R=np.stack([frames[x][0] for x in links],axis=1)
        p=np.stack([frames[x][1] for x in links],axis=1)+np.einsum('fpij,pj->fpi',R,np.asarray(local))
        mask=np.zeros((pcount,self.n))
        for i,link in enumerate(links):mask[i,self.ancestor[link]]=1
        jv=np.cross(axis[:,None,:,:],p[:,:,None,:]-joint_p[:,None,:,:])
        jw=np.broadcast_to(axis[:,None,:,:],jv.shape).copy()
        for j in self.joints:
            if j['name'] in self.index and j['kind']=='prismatic':
                k=self.index[j['name']];jv[:,:,k]=axis[:,None,k];jw[:,:,k]=0
        jv*=mask[None,:,:,None];jw*=mask[None,:,:,None]
        Jv=np.concatenate((np.broadcast_to(np.eye(3),(f,pcount,3,3)),-skew(p),jv.transpose(0,1,3,2)),axis=-1)
        Jw=np.concatenate((np.zeros((f,pcount,3,3)),np.broadcast_to(np.eye(3),(f,pcount,3,3)),jw.transpose(0,1,3,2)),axis=-1)
        return p,Jv,Jw

    def mass_matrix(self,state):
        ins=self.inertials;f=len(state[1]);d=6+self.n
        _,jv,jw=self.points(state,[i['link'] for i in ins],[i['p'] for i in ins])
        r=np.stack([product(state[0][i['link']][0],i['R']) for i in ins],axis=1)
        I=product(product(r,np.array([i['I'] for i in ins])),r.swapaxes(-1,-2))
        a=(jv*np.sqrt([i['mass'] for i in ins])[None,:,None,None]).reshape(f,-1,d)
        wj=(product(I,jw)).reshape(f,-1,d);w=jw.reshape(f,-1,d)
        M=product(a.swapaxes(-1,-2),a)+product(w.swapaxes(-1,-2),wj)
        return (M+M.swapaxes(-1,-2))*.5

    def mobilities(self,state,damping=1e-6):
        M=self.mass_matrix(state)
        A=inverse_spd(M)
        # Legacy fixed-root block uses the same rigid-body mass parameters.
        fixed=symmetric_pinv(M[:,6:,6:])
        _,v,w=self.points(state,['left_ankle_roll_link','right_ankle_roll_link'],np.zeros((2,3)))
        jl=np.concatenate((v[:,0],w[:,0]),axis=1)
        jr=np.concatenate((v[:,1],w[:,1]),axis=1)
        js=np.concatenate((jl,jr),axis=1)
        return M,dict(fixed=fixed,fb_free=A,fb_stance=constrained_inverse(A,js,damping),
                      fb_left=constrained_inverse(A,jl,damping),fb_right=constrained_inverse(A,jr,damping)),js
