"""Extended Wang construction: thickness contacts are additional G2 joins.

The saved handle lengths are our constrained fit, NOT constants from Wang.
All coordinates and handle lengths are mm; angles are degrees.
"""
import numpy as np
from profiles import Curve, reference_geometry, quartic_tail, cross


def root_section(p):
    a,d,b,e,h,ts,tp,us,up,th,rear,front=reference_geometry(p)
    v=np.asarray(p['fitted_handles'])
    x=p['maximum_thickness_axial_fraction']*p['te'][0]
    radius=p['max_thickness_mm']/2
    center=np.array([x,v[8]])
    q=center+[0,radius];w=center-[0,radius];u=np.array([1.,0.])
    s0=Curve(np.array([a,a+v[0]*ts,q-v[1]*u,q]))
    s1=Curve(np.array([q,q+v[2]*u,h-v[3]*th,h]))
    p0=Curve(np.array([d,d+v[4]*tp,w-v[5]*u,w]))
    p1=Curve(np.array([w,w+v[6]*u,e-v[7]*up,e]))
    cp=s1.points
    first=3*(cp[3]-cp[2]);second=6*(cp[3]-2*cp[2]+cp[1])
    curvature=cross(first,second)/np.linalg.norm(first)**3
    tail=quartic_tail(h,b,th,us,curvature)
    return [s0,s1,tail]+rear+[p1.reverse(),p0.reverse()]+front


def derivative(curve,t):
    a=curve.points;n=len(a)-1
    d=Curve(n*np.diff(a,axis=0)).trace(np.atleast_1d(t))
    dd=Curve(n*(n-1)*np.diff(a,n=2,axis=0)).trace(np.atleast_1d(t))
    return d,dd


def verify_root(p,curves):
    jumps=[]
    for i,j in [(0,1),(1,2),(5,6)]:
        u,uu=derivative(curves[i],1);v,vv=derivative(curves[j],0)
        np.testing.assert_allclose(u/np.linalg.norm(u),v/np.linalg.norm(v),atol=1e-8)
        ku=cross(u,uu)/np.linalg.norm(u)**3;kv=cross(v,vv)/np.linalg.norm(v)**3
        np.testing.assert_allclose(ku,kv,atol=1e-7)
        jumps.append(float(abs(ku-kv)[0]))
    for i in [0,1,2,5,6]:
        c=curves[i] if i<3 else curves[i].reverse()
        d,dd=derivative(c,np.linspace(0,1,1001))
        assert np.min(d[:,0])>0
        assert np.max(cross(d,dd))<1e-6
    return jumps
