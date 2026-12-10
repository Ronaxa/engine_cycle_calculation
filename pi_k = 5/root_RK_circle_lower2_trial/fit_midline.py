import os,sys,json
from pathlib import Path
for name in ['codex_wang_deps','codex_turbine_scipy']:
 sys.path.insert(0,str(Path(os.environ['TEMP'])/name))
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'wang_profiles'))
from profiles import *
from scipy.optimize import differential_evolution
fit=json.loads((HERE.parent/'root_RK_circle_lower_trial/fit.json').read_text(encoding='utf8'))
p=fit['p']
a,d,b,e,h,ts,tp,us,up,tt,ra,fa=reference_geometry(p)
tp=tangent(0.)
c1=np.array(p['le'])+[p['r_le_mm'],0.]
d=c1-p['r_le_mm']*normal(tp)
fa[0]=Arc(c1,p['r_le_mm'],-np.pi/2,-np.pi)
ts=tangent(65.)
a=c1+p['r_le_mm']*normal(ts)
fa[1]=Arc(c1,p['r_le_mm'],-np.pi,np.deg2rad(65)-1.5*np.pi)
def build(v):
 cp=controls(a,h,ts,tt,v[:2]);pr=controls(d,e,tp,up,v[2:4])
 d1=3*(cp[3]-cp[2]);d2=6*(cp[3]-2*cp[2]+cp[1])
 return [Curve(cp),quartic_tail(h,b,tt,us,cross(d1,d2)/np.linalg.norm(d1)**3)]+ra+[Curve(pr).reverse()]+fa
def objective(v):
 try:
  cc=build(v);poly=Polygon(trace(cc,100))
  if not poly.is_valid:return 1e5
  mic=maximum_inscribed_circle(poly,tolerance=.003);x,y=mic.coords[0]
  gap=poly.distance(translate(poly,yoff=p['pitch_mm']))
  loss=300*(x-3.26367)**2+30*(y-1.17155)**2+300*(2*mic.length-3.66299)**2+300*(gap-p['throat_mm'])**2+.03*(poly.area-26.75)**2
  for c in [cc[0],cc[1],cc[4].reverse()]:
   n=len(c.points)-1;dv=Curve(n*np.diff(c.points,axis=0)).trace(np.linspace(0,1,80));dd=Curve(n*(n-1)*np.diff(c.points,n=2,axis=0)).trace(np.linspace(0,1,80));k=cross(dv,dd)/np.linalg.norm(dv,axis=1)**3
   loss+=100*np.sum(np.minimum(dv[:,0],0)**2)+10*np.sum(np.maximum(k,0)**2)
   loss+=.02*np.mean(k*k)
  return loss
 except Exception:return 1e5
res=differential_evolution(objective,[(.05,1.6),(.02,1.6),(.1,1.1),(.1,1.1)],maxiter=130,popsize=10,seed=19,tol=1e-6)
fit['v'][:4]=res.x.tolist();fit['objective']=float(res.fun)
(HERE/'fit.json').write_text(json.dumps(fit,ensure_ascii=False,indent=2),encoding='utf8')
print(res.fun,res.x,flush=True)



