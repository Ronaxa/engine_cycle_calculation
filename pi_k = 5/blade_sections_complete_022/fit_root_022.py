"""Constrained fitting for our root RK; not published Wang coefficients."""
import json
from pathlib import Path
from profiles import *
from scipy.optimize import minimize
p=SOURCE['sections'][3]
a,d,b,e,h,ts,tp,us,up,th,ra,fa=reference_geometry(p)
x=.22*p['te'][0];R=p['max_thickness_mm']/2
u=np.array([1.,0.]);tt=np.linspace(0,1,501)
def make(v):
 th=tangent(v[9]);c2=np.array(p["te"])-[p["r_te_mm"],0.]
 h=c2+[0,p["pitch_mm"]]-(p["throat_mm"]+p["r_te_mm"])*normal(th)
 c=np.array([x,v[8]]);q=c+[0,R];w=c-[0,R]
 cs=[Curve(np.array([a,a+v[0]*ts,q-v[1]*u,q])),Curve(np.array([q,q+v[2]*u,h-v[3]*th,h])),Curve(np.array([d,d+v[4]*tp,w-v[5]*u,w])),Curve(np.array([w,w+v[6]*u,e-v[7]*up,e]))]
 cp=cs[1].points;v1=3*(cp[3]-cp[2]);v2=6*(cp[3]-2*cp[2]+cp[1]);k=cross(v1,v2)/np.linalg.norm(v1)**3
 tail=quartic_tail(h,b,th,us,k)
 return cs,tail,c

def jets(curve):
 cp=curve.points;n=len(cp)-1
 dv=Curve(n*np.diff(cp,axis=0)).trace(tt);dd=Curve(n*(n-1)*np.diff(cp,n=2,axis=0)).trace(tt)
 k=cross(dv,dd)/np.linalg.norm(dv,axis=1)**3
 return dv,k

def eq(v):
 cs,tail,c=make(v);ks=[jets(z)[1] for z in cs]
 return np.array([ks[0][-1]-ks[1][0],ks[2][-1]-ks[3][0]])

def constraints(v):
 cs,tail,c=make(v)
 curves=cs+[tail];z=[z.trace(tt) for z in curves];js=[jets(z) for z in curves]
 s=np.vstack([z[0],z[1][1:],z[4][1:]]);pr=np.vstack([z[2],z[3][1:]])
 xs=np.linspace(d[0],e[0],240)
 width=np.interp(xs,s[:,0],s[:,1])-np.interp(xs,pr[:,0],pr[:,1])
 # circle lies inside: all profile boundaries stay outside it.
 dist=np.concatenate([np.linalg.norm(t-c,axis=1)-R for t in z])
 return np.concatenate([*[dv[:,0]-.0001 for dv,k in js],*[-k-(1e-5 if i==4 else 0) for i,(dv,k) in enumerate(js)],dist+1e-8,2*R-width+1e-7,width-.01])

def obj(v):
 cs,tail,c=make(v);loss=0
 for z in cs+[tail]:
  dv,k=jets(z);loss+=np.trapezoid(k*k*np.linalg.norm(dv,axis=1),tt)
 return loss
base=np.array([3.636890349834316, 0.6039436963282988, 7.939498319396243, 0.8378254028339372, 0.8601246589987841, 1.076246206312381, 9.366524302792214, 3.6126076021756286, 1.3911066322586112, -38.440186818058066])
bounds=[(.01,5),(.01,3.3),(.01,9),(.01,5),(.01,3),(.01,3),(.01,12),(.01,8),(1.,1.45),(-50.,-15.)]
best=None
for seed in range(1):
 start=base if seed==0 else np.clip(base*np.random.default_rng(seed).uniform(.7,1.3,10),np.array(bounds)[:,0]+.001,np.array(bounds)[:,1]-.001)
 res=minimize(obj,start,method='SLSQP',bounds=bounds,constraints=[dict(type='eq',fun=eq),dict(type='ineq',fun=constraints)],options=dict(maxiter=450,ftol=1e-10))
 violation=max(0,-min(constraints(res.x)),max(abs(eq(res.x))))
 print(seed,res.success,res.fun,violation,res.message,res.x,flush=True)
 if best is None or violation<best[0]:best=(violation,res)
 if violation<1e-6:break
v=best[1].x
cs,tail,c=make(v);cc=cs[:2]+[tail]+ra+[cs[3].reverse(),cs[2].reverse()]+fa
poly=Polygon(trace(cc,1000));mic=maximum_inscribed_circle(poly,tolerance=.00001)
print('FINAL',poly.is_valid,list(mic.coords),mic.length*2,poly.distance(translate(poly,yoff=p['pitch_mm'])),flush=True)
out=ROOT/'root_022_fit.json'
out.write_text(json.dumps(dict(handles=v.tolist(),violation=best[0],center=c.tolist(),target_x=x)),encoding='utf8')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
for z in cc:
 pts=z.trace(np.linspace(0,1,200));plt.plot(-pts[:,1],-pts[:,0])
plt.gca().add_patch(plt.Circle((-c[1],-c[0]),R,fill=False));plt.axis('equal');plt.savefig(ROOT/'root_022_fit_preview.png')
