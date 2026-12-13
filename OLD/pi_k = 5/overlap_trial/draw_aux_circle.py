import sys,os,json,math,copy
from pathlib import Path
for n in ['codex_wang_deps','codex_turbine_scipy']:sys.path.insert(0,str(Path(os.environ['TEMP'])/n))
import numpy as np
from scipy.optimize import least_squares
from shapely.geometry import Polygon,Point
from shapely.affinity import translate
from shapely import maximum_inscribed_circle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent;out=H/'middle_aux_circle';out.mkdir(exist_ok=True)
src=json.loads((H.parent/'six_sections_current/sections.json').read_text(encoding='utf8'));old=copy.deepcopy(src[4]);row=old['row'];ids=[i for i,c in enumerate(old['curves']) if c['type']=='bezier'];base=[np.array(old['curves'][i]['points_mm']) for i in ids];pitch=row['pitch_mm'];target=row['measured_gap_mm'];Cmain=np.array(row['max_circle_center_mm'])
def ev(cp,t):
 n=len(cp)-1
 return np.array([math.comb(n,k)*t**k*(1-t)**(n-k) for k in range(n+1)]).T@cp

def sample(c,N=160):
 t=np.linspace(0,1,N)
 if c['type']=='bezier':return ev(np.array(c['points_mm']),t)
 a=c['start_rad']+t*(c['end_rad']-c['start_rad']);return np.array(c['center_mm'])+c['radius_mm']*np.column_stack([np.cos(a),np.sin(a)])
def curves(z):
 cs=copy.deepcopy(old['curves'])
 for n,k in enumerate(ids):
  cp=base[n].copy();cp[1]=cp[0]+np.exp(z[n*6])*(cp[1]-cp[0]);cp[-2]=cp[-1]+np.exp(z[n*6+1])*(cp[-2]-cp[-1]);cp[2:4]+=z[n*6+2:n*6+6].reshape(2,2);cs[k]['points_mm']=cp.tolist()
 return cs

def residual(z):
 cs=curves(z);p=np.concatenate([sample(c) for c in cs]);poly=Polygon(p);C=np.array([1.15,z[12]])
 gap=poly.distance(translate(poly,yoff=pitch)) if poly.is_valid else 0
 res=[80*(np.ptp(p[:,1])-pitch-.05),50*(gap-target)]
 for n,k in enumerate(ids):
  cp=np.array(cs[k]['points_mm']);t=np.linspace(0,1,100);v=ev(5*np.diff(cp,axis=0),t);a=ev(20*np.diff(cp,n=2,axis=0),t);curv=(v[:,0]*a[:,1]-v[:,1]*a[:,0])/np.maximum(np.linalg.norm(v,axis=1)**3,1e-8)
  direction=np.sign(cp[-1,0]-cp[0,0]);res.extend(3*np.minimum(v[:,0]*direction-1,0));res.extend(2*np.maximum(curv*direction,0));res.extend(2*np.diff(curv));res.extend(.15*(cp-base[n]).ravel())
  pts=sample(cs[k],250);d=np.linalg.norm(pts-C,axis=1);res.append(15*(min(d)-.5));res.extend(10*np.minimum(d-.5,0))
  d=np.linalg.norm(pts-Cmain,axis=1);res.extend(3*np.minimum(d-.7,0));res.append(8*(min(d)-.7))
 return np.array(res)
z=np.zeros(13);z[12]=-.1
sol=least_squares(residual,z,bounds=(np.r_[np.tile([-2,-2,-6,-6,-6,-6],2),-1],np.r_[np.tile([2,2,6,6,6,6],2),1]),max_nfev=700,ftol=1e-10,xtol=1e-10,gtol=1e-10)
cs=curves(sol.x);pts=np.concatenate([sample(c,5000) for c in cs]);poly=Polygon(pts);mic=maximum_inscribed_circle(poly,tolerance=1e-6);C=np.array([1.15,sol.x[12]]);gap=poly.distance(translate(poly,yoff=pitch));overlap=np.ptp(pts[:,1])-pitch
report=dict(valid=poly.is_valid,overlap_mm=overlap,throat_mm=gap,throat_before_mm=target,aux_center_mm=C.tolist(),aux_diameter_mm=1.,aux_clearance_mm=Point(C).distance(poly.boundary)-.5,max_diameter_mm=2*mic.length,main_circle_clearance_mm=Point(Cmain).distance(poly.boundary)-.7)
# Preserve approved root from the overlap trial.
approved=json.loads((H/'sections.json').read_text(encoding='utf8'));src[3]=approved[3];src[4]['curves']=cs;src[4]['row'].update(max_circle_center_mm=list(mic.coords[0]),max_thickness_mm=2*mic.length,measured_gap_mm=gap,status='auxiliary_circle_trial');src[4]['aux_circle']={'center_mm':C.tolist(),'diameter_mm':1.}
fig,ax=plt.subplots(figsize=(12,7))
for off in [0,pitch]:
 p=np.concatenate([sample(c,900) for c in cs]);ax.fill(-p[:,1]+off,-p[:,0],color='#e5f0f7');ax.plot(-p[:,1]+off,-p[:,0],color='#17649a',lw=1.8)
 ax.add_patch(plt.Circle((-C[1]+off,-C[0]),.5,fill=False,color='#c66523',lw=1.3));ax.add_patch(plt.Circle((-Cmain[1]+off,-Cmain[0]),.7,fill=False,color='#188b70',lw=1.3))
ax.annotate('Дополнительная Ø1 мм',xy=(-C[1],-C[0]),xytext=(-2,1.1),arrowprops={'arrowstyle':'->'},fontsize=11)
ax.set_aspect('equal');ax.grid(alpha=.15);ax.set_xlabel('Окружная координата, мм');ax.set_ylabel('Осевая координата, мм');ax.set_title('РК — среднее: проба по твоему эскизу')
fig.text(.5,.04,f"Шаг {pitch:.3f} мм; осевое перекрытие {overlap:.3f} мм; горло {gap:.3f} мм (было {target:.3f})\nОранжевая — дополнительная окружность Ø1 мм; зелёная — исходная Ø1,4 мм.",ha='center');fig.tight_layout(rect=(0,.13,1,1));fig.savefig(out/'middle_aux_circle.png',dpi=180,bbox_inches='tight');(out/'sections.json').write_text(json.dumps(src,ensure_ascii=False,indent=2),encoding='utf8');(out/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(report))


