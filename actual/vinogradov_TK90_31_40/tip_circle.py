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

def shift(sec,p):
    blade=sec.blade
    le,te=[edge.center*1000 for edge in (blade.leading_edge,blade.trailing_edge)]
    b1,b2=np.radians([p['beta_in_metal'],p['beta_out_actual_flow']]) # zero incidence
    u=np.array([np.sin(b1),np.cos(b1)])
    v=np.array([np.sin(b2),-np.cos(b2)])
    h=le+u*np.linalg.solve(np.array([u,v]).T,te-le)[0]
    r=2.0527179986179642/2  # retained diameter of the 18° section, mm
    su=blade.suction.segments[0]
    def center(t):
        dx,dy=unit(su.evaluate(t,1))
        return su.evaluate(t)*1000-r*np.array([-dy,dx])
    t=brentq(lambda t:center(t)[0]-h[0],0,1)
    C=center(t)
    S=su.evaluate(t)*1000
    P=2*C-S
    T=unit(su.evaluate(t,1))
    pr=blade.pressure.segments
    A,B=pr[0].evaluate(0),pr[-1].evaluate(1)
    U,V=unit(pr[0].evaluate(0,1)),unit(pr[-1].evaluate(1,1))
    # Keep common normal and endpoints. Distribute turn over the full aft surface.
    parts=pair(A,P/1000,U,T,3.)+pair(P/1000,B,T,V,1.)
    assert all(0<e.start_angle-e.end_angle<np.pi for e in parts)
    assert abs(C[0]-h[0])<1e-8 and C[1]<h[1]
    result=replace(blade,pressure=CompositeCurve(parts),metadata=dict(blade.metadata,K_mm=h,Dmax_center_mm=C,Dmax_mm=2*r))
    area=abs(signed_integral(su)+signed_integral(blade.leading_edge)+signed_integral(blade.trailing_edge)-sum(map(signed_integral,parts)))/2
    return replace(sec,blade=result,area=area)
