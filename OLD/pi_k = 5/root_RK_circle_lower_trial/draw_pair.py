import os,sys,json
from pathlib import Path
for name in ['codex_wang_deps','codex_turbine_scipy']:
 sys.path.insert(0,str(Path(os.environ['TEMP'])/name))
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'wang_profiles'))
from profiles import Curve,Arc,trace
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from shapely.geometry import Polygon
from shapely.affinity import translate
from shapely.ops import nearest_points
fit=json.loads((HERE/'fit.json').read_text(encoding='utf8'))
data=json.loads((HERE/'curves.json').read_text(encoding='utf8'))
curves=[Curve(np.array(c['points_mm'])) if c['type']=='bezier' else Arc(np.array(c['center_mm']),c['radius_mm'],c['start_rad'],c['end_rad']) for c in data]
pitch=fit['p']['pitch_mm']
local=trace(curves,3000)
xy=np.column_stack([-local[:,1],-local[:,0]])
poly=Polygon(xy);neighbor=translate(poly,xoff=pitch)
assert poly.is_valid and neighbor.is_valid and not poly.intersects(neighbor)
gap=poly.distance(neighbor)
fig,ax=plt.subplots(figsize=(11,8))
for off in [0,pitch]:
 ax.fill(xy[:,0]+off,xy[:,1],facecolor='#e5f0f7',edgecolor='none')
 for c in curves:
  z=c.trace(np.linspace(0,1,700));ax.plot(-z[:,1]+off,-z[:,0],color='#17649a',lw=2)
result=json.loads((HERE/'comparison.json').read_text(encoding='utf8'))[1]
cx,cy=result['center_mm'];r=result['max_diameter_mm']/2
for off in [0,pitch]:
 ax.add_patch(plt.Circle((-cy+off,-cx),r,fill=False,color='#188b70',lw=1.2))
 ax.plot([-cy+off],[-cx],'+',color='#188b70',ms=5)
ax.annotate('',xy=(0,1.05),xytext=(pitch,1.05),arrowprops=dict(arrowstyle='<->',color='#333333'))
for x in [0,pitch]:ax.plot([x,x],[.15,1.35],color='.5',lw=.8)
ax.text(pitch/2,1.35,f'Шаг t = {pitch:.3f} мм',ha='center',fontsize=12)
aa,bb=nearest_points(poly,neighbor)
ax.plot([aa.x,bb.x],[aa.y,bb.y],'--',color='#c66523',lw=1.3)
ax.text((aa.x+bb.x)/2+.3,(aa.y+bb.y)/2,f'Минимальный просвет\n{gap:.3f} мм',fontsize=10,color='#9b4b17')
ax.set_aspect('equal');ax.set_xlim(-4,17);ax.set_ylim(-12,2.4)
ax.set_xlabel('Окружная координата, мм');ax.set_ylabel('Осевая координата, мм');ax.grid(alpha=.2)
ax.set_title('Корень РК • два соседних профиля',fontsize=17,pad=20)
fig.text(.5,.025,'Копия профиля сдвинута по окружному направлению на один шаг. Геометрический эскиз.',ha='center',fontsize=10)
fig.tight_layout(rect=(0,.05,1,1))
fig.savefig(HERE/'RK_root_pair.png',dpi=180,bbox_inches='tight',pad_inches=.2)
fig.savefig(HERE/'RK_root_pair.svg',bbox_inches='tight',pad_inches=.2)
print('pitch',pitch,'gap',gap)

