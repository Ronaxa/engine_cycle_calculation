import sys,os,json,math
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
H=Path(__file__).resolve().parent
src=json.loads((H.parent/'six_sections_current/sections.json').read_text(encoding='utf8'))
def ev(cp,t):
 n=len(cp)-1
 return np.array([math.comb(n,k)*t**k*(1-t)**(n-k) for k in range(n+1)]).T@cp
def elevate(cp,N=7):
 n=len(cp)-1
 return np.array([sum((math.comb(n,k)*math.comb(N-n,i-k)/math.comb(N,i)*cp[k] for k in range(n+1) if 0<=i-k<=N-n),np.zeros(2)) for i in range(N+1)])
def sample(c,N=250):
 t=np.linspace(0,1,N)
 if c['type']=='bezier':return ev(np.array(c['points_mm']),t)
 a=c['start_rad']+t*(c['end_rad']-c['start_rad']);return np.array(c['center_mm'])+c['radius_mm']*np.column_stack([np.cos(a),np.sin(a)])
fig,axs=plt.subplots(1,2,figsize=(14,8));reports=[]
for j,idx in enumerate([3,4]):
 item=src[idx];row=item['row'];old=json.loads(json.dumps(item));ids=[k for k,c in enumerate(item['curves']) if c['type']=='bezier'];base=[elevate(np.array(item['curves'][k]['points_mm'])) for k in ids];pitch=row['pitch_mm'];targetgap=row['measured_gap_mm'];targetwidth=pitch+.15
 def curves(z):
  cs=json.loads(json.dumps(old['curves']))
  for n,k in enumerate(ids):
   cp=base[n].copy();cp[2:6]+=z[n*8:(n+1)*8].reshape(4,2);cs[k]['points_mm']=cp.tolist()
  return cs
 def residual(z):
  cs=curves(z);p=np.concatenate([sample(c,100) for c in cs]);poly=Polygon(p)
  width=np.ptp(p[:,1]);gap=poly.distance(translate(poly,yoff=pitch)) if poly.is_valid else 0
  res=[20*(width-targetwidth),20*(gap-targetgap)]
  # Root circle is prescribed at a movable center; enforce containment and contact.
  if j==0:
   C=z[16:18];dist=np.linalg.norm(p-C,axis=1);res.extend(.01*np.minimum(dist-2,0));
   for k in ids:res.append(.01*(np.min(np.linalg.norm(sample(cs[k],150)-C,axis=1))-2))
  for n,k in enumerate(ids):
   cp=np.array(cs[k]['points_mm']);v=ev(7*np.diff(cp,axis=0),np.linspace(0,1,60));acc=ev(42*np.diff(cp,n=2,axis=0),np.linspace(0,1,60));origv=base[n][-1,0]-base[n][0,0];res.extend(.2*np.minimum(v[:,0]*np.sign(origv),0));cross=v[:,0]*acc[:,1]-v[:,1]*acc[:,0];sgn=np.sign(np.median(cross));res.extend(.002*np.minimum(sgn*cross,0))
  res.extend(.002*z[:16]);return np.array(res)
 z=np.zeros(18 if j==0 else 16)
 if j==0:z[16:]=row['max_circle_center_mm'];z[17]+=.5
 sol=least_squares(residual,z,max_nfev=450,ftol=1e-8,xtol=1e-8,gtol=1e-8)
 cs=curves(sol.x);poly=Polygon(np.concatenate([sample(c,3000) for c in cs]));mic=maximum_inscribed_circle(poly,tolerance=1e-5);width=poly.bounds[3]-poly.bounds[1];gap=poly.distance(translate(poly,yoff=pitch));report=dict(section=row['section'],valid=poly.is_valid,overlap_mm=width-pitch,throat_before_mm=targetgap,throat_after_mm=gap,Dmax_mm=2*mic.length,area_mm2=poly.area)
 print(report,flush=True);reports.append(report)
 item['curves']=cs;row.update(max_thickness_mm=2*mic.length,max_circle_center_mm=list(mic.coords[0]),measured_gap_mm=gap,status='overlap_trial')
 ax=axs[j]
 for off in [0,pitch]:
  for obj,col,ls in [(old,'.6','--'),(item,'#17649a','-')]:
   p=np.concatenate([sample(c,800) for c in obj['curves']]);ax.plot(-p[:,1]+off,-p[:,0],color=col,ls=ls,lw=1.5)
  C=list(mic.coords[0]);ax.add_patch(plt.Circle((-C[1]+off,-C[0]),mic.length,fill=False,color='#188b70'))
 ax.set_aspect('equal');ax.grid(alpha=.2);ax.set_title('РК — '+row['section']);ax.set_xlabel('Окружная координата, мм');ax.set_ylabel('Осевая координата, мм');ax.text(.5,-.28,f"Перекрытие {width-pitch:.3f} мм; Dmax {2*mic.length:.3f} мм\nГорло: {targetgap:.3f} → {gap:.3f} мм",ha='center',transform=ax.transAxes)
fig.suptitle('Проба перекрытия • серый пунктир — предыдущий профиль');fig.tight_layout(rect=(0,.08,1,.95));fig.savefig(H/'overlap_trial.png',dpi=160,bbox_inches='tight');(H/'sections.json').write_text(json.dumps(src,ensure_ascii=False,indent=2),encoding='utf8');(H/'verification.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2),encoding='utf8')


