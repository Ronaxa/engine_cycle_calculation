import os,sys,json
from pathlib import Path
for name in ['codex_wang_deps','codex_turbine_scipy']:
 sys.path.insert(0,str(Path(os.environ['TEMP'])/name))
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'wang_profiles'))
from profiles import Curve,Arc,trace
import numpy as np
from scipy.optimize import minimize_scalar
from shapely.geometry import Polygon,Point,LineString
from shapely.affinity import translate
from shapely.ops import nearest_points
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
data=json.loads((HERE/'curves.json').read_text(encoding='utf8'))
cc=[Curve(np.array(z['points_mm'])) if z['type']=='bezier' else Arc(np.array(z['center_mm']),z['radius_mm'],z['start_rad'],z['end_rad']) for z in data]
poly=Polygon(trace(cc,2500));assert poly.is_valid
fit=json.loads((HERE/'fit.json').read_text(encoding='utf8'));pitch=fit['p']['pitch_mm']
result=json.loads((HERE/'comparison.json').read_text(encoding='utf8'))[1]
circles=[dict(axial_mm=result['center_mm'][0],circumferential_mm=result['center_mm'][1],diameter_mm=result['max_diameter_mm'])]
for x in [4.5,5.8,7.1,8.4,9.7,10.6]:
 segment=poly.intersection(LineString([(x,-30),(x,30)]))
 assert segment.geom_type=='LineString'
 ylo,yhi=segment.bounds[1],segment.bounds[3]
 def radius(y):return Point(x,y).distance(poly.boundary)
 sol=minimize_scalar(lambda y:-radius(y),bounds=(ylo,yhi),method='bounded',options={'xatol':1e-11})
 r=radius(sol.x)
 circles.append(dict(axial_mm=x,circumferential_mm=float(sol.x),diameter_mm=2*r))
for c in circles:
 center=Point(c['axial_mm'],c['circumferential_mm']);r=c['diameter_mm']/2
 assert poly.contains(center)
 assert center.distance(poly.boundary)>=r-1e-5
 disk=center.buffer(r,quad_segs=512)
 assert poly.buffer(1e-5).covers(disk)
assert np.all(np.diff([c['diameter_mm'] for c in circles])<0)
fig,ax=plt.subplots(figsize=(11,8))
for off in [0,pitch]:
 for c in cc:
  z=c.trace(np.linspace(0,1,1000));ax.plot(-z[:,1]+off,-z[:,0],color='#17649a',lw=1.8)
 for i,c in enumerate(circles):
  x=-c['circumferential_mm']+off;y=-c['axial_mm']
  ax.add_patch(plt.Circle((x,y),c['diameter_mm']/2,fill=False,color='#188b70' if i==0 else '#555555',lw=1.1))
  if off==0:ax.text(x,y,str(i+1),ha='center',va='center',fontsize=8,color='#555555',bbox=dict(facecolor='white',edgecolor='none',pad=.3))
 ax.plot([-c['circumferential_mm']+off for c in circles],[-c['axial_mm'] for c in circles],ls='-.',color='#ce812b',lw=1)
ax.annotate('',xy=(0,1.05),xytext=(pitch,1.05),arrowprops=dict(arrowstyle='<->'))
ax.text(pitch/2,1.35,f'Шаг t = {pitch:.3f} мм',ha='center')
ax.set_aspect('equal');ax.set_xlim(-4,17);ax.set_ylim(-12,2)
ax.grid(alpha=.15);ax.set_xlabel('Окружная координата, мм');ax.set_ylabel('Осевая координата, мм')
ax.set_title('Корень РК • ряд вписанных окружностей',fontsize=17,pad=20)
diam=' → '.join(f"{c['diameter_mm']:.2f}" for c in circles)
fig.text(.5,.045,f'Диаметры окружностей 1–7, мм: {diam}',ha='center',fontsize=11)
fig.text(.5,.015,'Контур сохранён. Штрихпунктир — линия центров окружностей; геометрический эскиз.',ha='center',fontsize=10)
fig.tight_layout(rect=(0,.08,1,1));fig.savefig(HERE/'RK_inscribed_circles.png',dpi=180,bbox_inches='tight',pad_inches=.2)
fig.savefig(HERE/'RK_inscribed_circles.svg',bbox_inches='tight',pad_inches=.2)
(HERE/'inscribed_circles.json').write_text(json.dumps(circles,indent=2),encoding='utf8')
print(json.dumps(circles,indent=2))
