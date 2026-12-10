import os,sys,json,math
from pathlib import Path
for name in ['codex_wang_deps','codex_turbine_scipy']:
 sys.path.insert(0,str(Path(os.environ['TEMP'])/name))
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'root_RK_circle_lower2_trial'
sys.path.insert(0,str(HERE.parent/'wang_profiles'))
from profiles import Curve,Arc,trace
from scipy.optimize import brentq
import numpy as np
from numpy.polynomial import Polynomial as P
from shapely.geometry import Polygon
from shapely.affinity import translate
from shapely import maximum_inscribed_circle
from shapely.ops import nearest_points
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
data=json.loads((OLD/'curves.json').read_text(encoding='utf8'))
old=[Curve(np.array(c['points_mm'])) if c['type']=='bezier' else Arc(np.array(c['center_mm']),c['radius_mm'],c['start_rad'],c['end_rad']) for c in data]
fit=json.loads((OLD/'fit.json').read_text(encoding='utf8'));pitch=fit['p']['pitch_mm']
def split(c,t):
 levels=[c.points]
 for _ in range(len(c.points)-1):levels.append((1-t)*levels[-1][:-1]+t*levels[-1][1:])
 return Curve(np.array([z[0] for z in levels])),Curve(np.array([z[-1] for z in levels[::-1]]))
def power(cp):
 n=len(cp)-1;t=P([0,1]);return sum((P([v])*math.comb(n,i)*t**i*(1-t)**(n-i) for i,v in enumerate(cp)),P([0]))
def modify(c,amplitude):
 # Global axial envelope has zero first and second derivatives at both ends.
 lo,hi=4.95,11.05
 pieces=[];rest=c
 for x in [lo,hi]:
  if rest.points[0,0]<x<rest.points[-1,0]:
   t=brentq(lambda t:rest.trace(np.array([t]))[0,0]-x,0,1)
   a,rest=split(rest,t);pieces.append(a)
 pieces.append(rest);out=[]
 for z in pieces:
  if z.points[0,0]>=lo-1e-8 and z.points[-1,0]<=hi+1e-8:
   x=power(z.points[:,0]);y=power(z.points[:,1]);u=(x-lo)/(hi-lo)
   y=y+amplitude*64*u**3*(1-u)**3
   n=max(x.degree(),y.degree());pts=[]
   for i in range(n+1):
    pts.append([sum(q.coef[k]*math.comb(i,k)/math.comb(n,k) for k in range(min(i,q.degree())+1)) for q in [x,y]])
   z=Curve(np.array(pts))
  out.append(z)
 return out
new=[]
for i,c in enumerate(old):
 if i in [0,1]:new.extend(modify(c,.65))
 elif i==4:new.extend([z.reverse() for z in modify(c.reverse(),-.40)[::-1]])
 else:new.append(c)
results=[]
for cc in [old,new]:
 poly=Polygon(trace(cc,1500));assert poly.is_valid
 mic=maximum_inscribed_circle(poly,tolerance=1e-6)
 results.append(dict(area_mm2=poly.area,max_diameter_mm=2*mic.length,center_mm=list(mic.coords[0]),gap_mm=poly.distance(translate(poly,yoff=pitch))))
assert abs(results[1]['max_diameter_mm']-results[0]['max_diameter_mm'])<.002
assert np.linalg.norm(np.array(results[1]['center_mm'])-results[0]['center_mm'])<.002
serial=[dict(type='bezier',points_mm=c.points.tolist()) if isinstance(c,Curve) else dict(type='arc',center_mm=c.center.tolist(),radius_mm=c.radius,start_rad=c.start,end_rad=c.end) for c in new]
(HERE/'curves.json').write_text(json.dumps(serial,indent=2),encoding='utf8')
(HERE/'fit.json').write_text(json.dumps(fit,ensure_ascii=False,indent=2),encoding='utf8')
(HERE/'comparison.json').write_text(json.dumps(results,indent=2),encoding='utf8')
fig,ax=plt.subplots(figsize=(11,8))
for off in [0,pitch]:
 for c in old:
  z=c.trace(np.linspace(0,1,400));ax.plot(-z[:,1]+off,-z[:,0],color='#999999',lw=1,ls='--')
 z=trace(new,800);ax.fill(-z[:,1]+off,-z[:,0],color='#e5f0f7')
 for c in new:
  z=c.trace(np.linspace(0,1,500));ax.plot(-z[:,1]+off,-z[:,0],color='#17649a',lw=2)
 cx,cy=results[1]['center_mm'];r=results[1]['max_diameter_mm']/2
 ax.add_patch(plt.Circle((-cy+off,-cx),r,fill=False,color='#188b70',lw=1.2))
poly=Polygon(np.column_stack([-trace(new,2000)[:,1],-trace(new,2000)[:,0]]))
a,b=nearest_points(poly,translate(poly,xoff=pitch))
ax.plot([a.x,b.x],[a.y,b.y],ls='--',color='#c66523')
ax.text((a.x+b.x)/2+.2,(a.y+b.y)/2,f"Просвет {results[1]['gap_mm']:.3f} мм",color='#9b4b17')
ax.annotate('',xy=(0,1),xytext=(pitch,1),arrowprops=dict(arrowstyle='<->'))
ax.text(pitch/2,1.3,f'Шаг {pitch:.3f} мм',ha='center')
ax.set_aspect('equal');ax.set_xlim(-4,17);ax.set_ylim(-12,2)
ax.set_xlabel('Окружная координата, мм');ax.set_ylabel('Осевая координата, мм');ax.grid(alpha=.2)
ax.set_title('Корень РК • более полная нижняя часть',fontsize=16,pad=20)
fig.text(.5,.015,'Серый пунктир — предыдущий контур. Кромки и верх сохранены. Геометрический эскиз.',ha='center',fontsize=10)
fig.tight_layout(rect=(0,.04,1,1));fig.savefig(HERE/'RK_root_full_tail.png',dpi=180,bbox_inches='tight',pad_inches=.2)
print(json.dumps(results,indent=2))
