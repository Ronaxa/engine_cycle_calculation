import sys,os,json,math,copy
from pathlib import Path
for n in ['codex_wang_deps','codex_turbine_scipy']:sys.path.insert(0,str(Path(os.environ['TEMP'])/n))
import numpy as np
from scipy.optimize import least_squares
from shapely.geometry import Polygon
from shapely.affinity import translate
from shapely import maximum_inscribed_circle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent;out=H/'middle_lower';out.mkdir(exist_ok=True)
src=json.loads((H/'sections.json').read_text(encoding='utf8'));old=copy.deepcopy(src[4]);row=old['row'];cs0=old['curves'];ids=[i for i,c in enumerate(cs0) if c['type']=='bezier'];base=[np.array(cs0[k]['points_mm']) for k in ids];pitch=row['pitch_mm'];targetgap=row['measured_gap_mm'];C0=np.array(row['max_circle_center_mm']);cx=C0[0]+.7;R=.95

def ev(cp,t):
 n=len(cp)-1
 return np.array([math.comb(n,k)*t**k*(1-t)**(n-k) for k in range(n+1)]).T@cp

def sample(c,N=180):
 t=np.linspace(0,1,N)
 if c['type']=='bezier':return ev(np.array(c['points_mm']),t)
 a=c['start_rad']+t*(c['end_rad']-c['start_rad']);return np.array(c['center_mm'])+c['radius_mm']*np.column_stack([np.cos(a),np.sin(a)])

def curves(z):
 cs=copy.deepcopy(cs0)
 for n,k in enumerate(ids):
  cp=base[n].copy();cp[1]=cp[0]+np.exp(z[n*10])*(cp[1]-cp[0]);cp[-2]=cp[-1]+np.exp(z[n*10+1])*(cp[-2]-cp[-1]);cp[2:6]+=z[n*10+2:n*10+10].reshape(4,2);cs[k]['points_mm']=cp.tolist()
 return cs

signs=[]
for cp in base:
 t=np.linspace(0,1,80);v=ev(7*np.diff(cp,axis=0),t);a=ev(42*np.diff(cp,n=2,axis=0),t);signs.append(np.sign(np.median(v[:,0]*a[:,1]-v[:,1]*a[:,0])))

def residual(z):
 cs=curves(z);p=np.concatenate([sample(c) for c in cs]);poly=Polygon(p);C=np.array([cx,z[20]])
 gap=poly.distance(translate(poly,yoff=pitch)) if poly.is_valid else 0
 res=[30*(np.ptp(p[:,1])-pitch-.15),30*(gap-targetgap)]
 for n,k in enumerate(ids):
  cp=np.array(cs[k]['points_mm']);t=np.linspace(0,1,100);v=ev(7*np.diff(cp,axis=0),t);a=ev(42*np.diff(cp,n=2,axis=0),t);speed=np.linalg.norm(v,axis=1);curv=(v[:,0]*a[:,1]-v[:,1]*a[:,0])/np.maximum(speed**3,1e-8)
  res.extend(.3*np.minimum(signs[n]*curv,0));res.extend(2*np.minimum(v[:,0]*np.sign(cp[-1,0]-cp[0,0])-2,0));res.extend(.5*np.diff(curv));res.extend(.03*np.diff(cp,n=2,axis=0).ravel());res.extend(2*np.maximum(np.abs(curv)-1.5,0))
  dist=np.linalg.norm(sample(cs[k],250)-C,axis=1);res.append(12*(np.min(dist)-R));res.extend(5*np.minimum(dist-R,0))
  tt=z[21+n];P=ev(cp,np.array([tt]))[0];V=ev(7*np.diff(cp,axis=0),np.array([tt]))[0];res.append(10*np.dot(P-C,V)/np.linalg.norm(V));res.append(10*(np.linalg.norm(P-C)-R))
 S=ev(np.array(cs[ids[0]]['points_mm']),np.array([z[21]]))[0];P=ev(np.array(cs[ids[1]]['points_mm']),np.array([z[22]]))[0];res.extend(20*(S+P-2*C));res.extend(.0005*z[:20]);return np.array(res)
# contact orientation follows clockwise contour: interior to right for both sides.
# Use distance and tangency instead of imposing a particular normal sign.
s=Path(__file__)
z=np.zeros(23);z[20]=C0[1]-.5
for n,cp in enumerate(base):
 t=np.linspace(.01,.99,300);z[21+n]=t[np.argmin(np.linalg.norm(ev(cp,t)-[cx,z[20]],axis=1))]
lo=np.r_[np.tile([-2,-2]+[-8]*8,2),-10,.001,.001];hi=np.r_[np.tile([2,2]+[8]*8,2),10,.999,.999]
sol=least_squares(residual,z,bounds=(lo,hi),max_nfev=700,ftol=1e-9,xtol=1e-9,gtol=1e-9)
cs=curves(sol.x);poly=Polygon(np.concatenate([sample(c,4000) for c in cs]));mic=maximum_inscribed_circle(poly,tolerance=1e-6);gap=poly.distance(translate(poly,yoff=pitch));center=np.array(mic.coords[0]);report=dict(valid=poly.is_valid,overlap_mm=poly.bounds[3]-poly.bounds[1]-pitch,throat_mm=gap,throat_before_mm=targetgap,Dmax_mm=2*mic.length,center_before_mm=C0.tolist(),center_after_mm=center.tolist(),lowered_mm=center[0]-C0[0])
item=src[4];item['curves']=cs;item['row'].update(max_thickness_mm=2*mic.length,max_circle_center_mm=center.tolist(),measured_gap_mm=gap,status='lowered_circle_smooth_trial')
fig,ax=plt.subplots(figsize=(12,7))
for off in [0,pitch]:
 for obj,col,ls in [(old,'.65','--'),(item,'#17649a','-')]:
  pts=np.concatenate([sample(c,1000) for c in obj['curves']]);ax.plot(-pts[:,1]+off,-pts[:,0],color=col,ls=ls,lw=1.6)
 ax.add_patch(plt.Circle((-center[1]+off,-center[0]),mic.length,fill=False,color='#188b70',lw=1.4));ax.add_patch(plt.Circle((-C0[1]+off,-C0[0]),row['max_thickness_mm']/2,fill=False,color='.65',ls='--',lw=.8))
ax.set_aspect('equal');ax.grid(alpha=.2);ax.set_xlabel('Окружная координата, мм');ax.set_ylabel('Осевая координата, мм');ax.set_title('РК — среднее: окружность ниже, плавный вход')
fig.text(.5,.04,f"Окружность ниже на {report['lowered_mm']:.3f} мм; Dmax={2*mic.length:.3f} мм; перекрытие={report['overlap_mm']:.3f} мм\nГорло: {targetgap:.3f} → {gap:.3f} мм. Серый пунктир — предыдущий вариант.",ha='center');fig.tight_layout(rect=(0,.12,1,1));fig.savefig(out/'middle_lower.png',dpi=180,bbox_inches='tight')
(out/'sections.json').write_text(json.dumps(src,ensure_ascii=False,indent=2),encoding='utf8');(out/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(report),flush=True)



