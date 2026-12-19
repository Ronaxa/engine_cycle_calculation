import os,sys,math
from pathlib import Path
if os.environ.get('TEMP'):
    for name in ['codex_wang_deps', 'codex_turbine_scipy']:
        sys.path.insert(0, str(Path(os.environ['TEMP']) / name))
import numpy as np
from shapely.geometry import Polygon
from shapely.affinity import translate
from shapely import maximum_inscribed_circle
from math import comb
def unit(deg):return np.array([np.cos(np.deg2rad(deg)),np.sin(np.deg2rad(deg))])
def normal(t):return np.array([-t[1],t[0]])
def evaluate(cp,t):
 n=len(cp)-1
 return np.array([comb(n,i)*t**i*(1-t)**(n-i) for i in range(n+1)]).T@cp
def control(a,b,t0,t1,f=(2/3,2/3)):
 lengths=np.linalg.solve(np.column_stack([t0,t1]),b-a)
 if min(lengths)<=0:raise ValueError('Tangents do not meet forward of both ends')
 return np.array([a,a+f[0]*lengths[0]*t0,b-f[1]*lengths[1]*t1,b])
def build(p,v=(2/3,2/3,2/3,2/3)):
 ba=p['ba'];r=p['r1'];r2=p['r2'];q=p.get('M_fraction',.5)
 # E=(0,0), M on x=q*ba, A at x=ba: p.80, fig.28.
 M=np.array([q*ba,q*ba/np.tan(np.deg2rad(p['b1']))])
 A=M+np.array([(1-q)*ba,-(1-q)*ba/np.tan(np.deg2rad(p['b2']))])
 ts=unit(90-p['b1']+p['g1']*(1-p['split1']));tp=unit(90-p['b1']-p['g1']*p['split1'])
 us=unit(p['b2']-90-p['g2']*(1-p['split2']));up=unit(p['b2']-90+p['g2']*p['split2'])
 C1=np.array([r,0.]);C2=A-[r2,0.]
 a=C1+r*normal(ts);d=C1-r*normal(tp);b=C2+r2*normal(us);e=C2-r2*normal(up)
 s=control(a,b,ts,us,v[:2]);pr=control(d,e,tp,up,v[2:])
 def phase(z):return math.atan2(z[1],z[0])
 # Clockwise edge arcs. Surface endpoints are exactly tangent to circles.
 te0=phase(b-C2);te1=phase(e-C2)
 while te1>te0:te1-=2*np.pi
 le0=phase(d-C1);le1=phase(a-C1)
 while le1>le0:le1-=2*np.pi
 def arc(c,r,t0,t1,N):
  t=np.linspace(t0,t1,N);return c+r*np.column_stack([np.cos(t),np.sin(t)])
 def contour(N=500):return np.concatenate([evaluate(s,np.linspace(0,1,N)),arc(C2,r2,te0,te1,N//2),evaluate(pr,np.linspace(1,0,N)),arc(C1,r,le0,le1,N//2)])
 return dict(s=s,pr=pr,M=M,A=A,C1=C1,C2=C2,te_angles=[te0,te1],le_angles=[le0,le1],contour=contour)
# Входные данные отдельного эскиза РК с 46 лопатками.
# Сохранены из таблицы треугольников Manual (a8a68fe), радиусы в мм.
columns = 'r1 r2 c1 c1a c1u u1 w1 alpha1 beta1 c2 c2a c2u u2 w2 alpha2 beta2'.split()
flow = [dict(zip(columns, row)) for row in (
    (51.7922, 51.7922, 491.0350, 163.7380, 462.9312, 352.5383, 197.4759, 19.4786, 56.0120, 225.6982, 225.6982, 0.0000, 352.5383, 418.5964, 90.0000, 32.6277),
    (62.3822, 62.3822, 417.7681, 163.7380, 384.3437, 424.6225, 168.6195, 23.0750, 103.8201, 225.6982, 225.6982, 0.0000, 424.6225, 480.8783, 90.0000, 27.9918),
    (72.9723, 72.9723, 367.1046, 163.7380, 328.5661, 496.7067, 234.6943, 26.4890, 135.7600, 225.6982, 225.6982, 0.0000, 496.7067, 545.5797, 90.0000, 24.4365),
)]
widths=[11.4,8.47204016,6.4]
inputs=[]
for i,(f,ba) in enumerate(zip(flow,widths)):
 p=dict(name=['Втулка','Среднее','Периферия'][i],ba=ba,b1=f['beta1'],b2=f['beta2'],r1=.035*ba,r2=.25,g1=float(np.interp(f['beta1'],[30,60,90,120,150],[45,35,25,17,10])),g2=3.,split1=.2,split2=.2,pitch=2*np.pi*f['r1']/46,blade_count=46,flow=f)
 inputs.append(p)
if __name__=='__main__':
 for p in inputs:
  g=build(p);poly=Polygon(g['contour']());mic=maximum_inscribed_circle(poly,tolerance=.00001)
  print(p['name'],'valid',poly.is_valid,'b',np.linalg.norm(g['A']),'D',mic.length*2,'gap',poly.distance(translate(poly,yoff=p['pitch'])),'target',p['pitch']*np.sin(np.deg2rad(p['b2'])),flush=True)
