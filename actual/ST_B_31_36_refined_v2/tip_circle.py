"""Place Dmax on the horizontal through the flow-ray intersection.
Local coordinates in mm: first coordinate is downstream, second is right on paper.
"""
from dataclasses import replace
import numpy as np
from scipy.optimize import brentq
from modules.geometry.vinogradov import _arc_from_tangent, CircularArc, CompositeCurve, signed_integral

def unit(x):
    return x/np.linalg.norm(x)

def pair(a,b,u,v,k):
    # G1 biarc with prescribed tangent-distance ratio.
    d=b-a
    B=d@(u+k*v)
    D=d@d
    l=D/(B+np.sqrt(B*B+2*k*(1-u@v)*D))
    q=(k*(a+l*u)+b-k*l*v)/(1+k)
    f=_arc_from_tangent(a,q,u)
    e=_arc_from_tangent(b,q,-v)
    return f,CircularArc(e.center,e.radius,e.end_angle,e.start_angle)

def shift(sec,p,D=2.0527179986179642,k1=4.0,k2=1.,height=None,smooth=False):
    blade=sec.blade
    le,te=[edge.center*1000 for edge in (blade.leading_edge,blade.trailing_edge)]
    b1,b2=np.radians([p.get('beta_in_flow',p['beta_in_metal']),p['beta_out_actual_flow']]) # flow rays
    u=np.array([np.sin(b1),np.cos(b1)])
    v=np.array([np.sin(b2),-np.cos(b2)])
    h=le+u*np.linalg.solve(np.array([u,v]).T,te-le)[0]
    level=h[0] if height is None else height
    r=D/2
    su=blade.suction.segments[0]
    def center(t):
        dx,dy=unit(su.evaluate(t,1))
        return su.evaluate(t)*1000-r*np.array([-dy,dx])
    t=brentq(lambda t:center(t)[0]-level,0,1)
    C=center(t)
    S=su.evaluate(t)*1000
    P=2*C-S
    T=unit(su.evaluate(t,1))
    pr=blade.pressure.segments
    A,B=pr[0].evaluate(0),pr[-1].evaluate(1)
    U,V=unit(pr[0].evaluate(0,1)),unit(pr[-1].evaluate(1,1))
    # Keep common normal and endpoints. Distribute turn over the full aft surface.
    parts=(rounded_front(A,P/1000,U,T) if smooth else pair(A,P/1000,U,T,k1))+pair(P/1000,B,T,V,k2)
    assert all(0<e.start_angle-e.end_angle<np.pi for e in parts)
    assert abs(C[0]-level)<1e-8 and (height is not None or C[1]<h[1])
    result=replace(blade,pressure=CompositeCurve(parts),metadata=dict(blade.metadata,K_mm=h,Dmax_center_mm=C,Dmax_mm=2*r))
    area=abs(signed_integral(su)+signed_integral(blade.leading_edge)+signed_integral(blade.trailing_edge)-sum(map(signed_integral,parts)))/2
    return replace(sec,blade=result,area=area)

def rounded_front(a,b,u,v,n=12):
    """Equal-length tangent arcs in mm, minimising changes of curvature."""
    from scipy.optimize import minimize
    start=np.arctan2(u[1],u[0])
    turn=start-np.arctan2(v[1],v[0])
    def vectors(z):
        turns=z[:-1]*turn/n
        angles=start-np.cumsum(turns)+turns/2
        return z[-1]/n*np.sinc(turns/(2*np.pi))[:,None]*np.column_stack((np.cos(angles),np.sin(angles)))
    def closure(z):
        return np.r_[vectors(z).sum(axis=0)-(b-a)*1000,z[:-1].mean()-1]
    length=1000*np.linalg.norm(b-a)
    res=minimize(lambda z:np.sum(np.diff(z[:-1])**2)+.1*z[-2]**2,
                 np.r_[np.linspace(1.9,.1,n),length*1.04],method='SLSQP',
                 bounds=[(.01,5)]*n+[(length,2*length)],constraints={'type':'eq','fun':closure},
                 options={'ftol':1e-12,'maxiter':250})
    assert res.success and max(abs(closure(res.x)))<1e-8
    arcs=[]
    for vec in vectors(res.x):
        arc=_arc_from_tangent(a,a+vec/1000,u)
        arcs.append(arc)
        a=a+vec/1000
        u=unit(arc.evaluate(1,1))
    return tuple(arcs)
def root(sec,offset,level=9.,start=5.0):
    b=sec.blade
    e,f=b.pressure.segments
    def at(x):
        return brentq(lambda t:f.evaluate(t)[0]*1000-x,0,1)
    t,q=at(start),at(level)
    before=CircularArc(f.center,f.radius,f.start_angle,f.start_angle+t*(f.end_angle-f.start_angle))
    point=f.evaluate(q)-np.array([0,offset/1000])
    tangent=lambda u:unit(f.evaluate(u,1))
    parts=(e,before)+pair(f.evaluate(t),point,tangent(t),tangent(q),1)+pair(point,f.evaluate(1),tangent(q),tangent(1),1)
    assert all(0<a.start_angle-a.end_angle<np.pi for a in parts)
    area=abs(signed_integral(b.suction.segments[0])+signed_integral(b.leading_edge)+signed_integral(b.trailing_edge)-sum(map(signed_integral,parts)))/2
    return replace(sec,blade=replace(b,pressure=CompositeCurve(parts)),area=area)
