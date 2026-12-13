import os,sys,json
from pathlib import Path
for name in ['codex_wang_deps','codex_turbine_scipy']:
 sys.path.insert(0,str(Path(os.environ['TEMP'])/name))
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/'wang_profiles'))
from profiles import Curve,Arc,trace
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from shapely.geometry import Polygon
from shapely.affinity import translate
out=BASE/'six_sections_full_tail';out.mkdir(exist_ok=True)
old=json.loads((BASE/'blade_sections_complete_022/wang_curves.json').read_text(encoding='utf8'))
rows=json.loads((BASE/'six_sections_smooth_root/parameters.json').read_text(encoding='utf8'))
fit=json.loads((HERE/'fit.json').read_text(encoding='utf8'))
root_result=json.loads((HERE/'comparison.json').read_text(encoding='utf8'))[1]
fig,axs=plt.subplots(2,3,figsize=(16,11));fig.subplots_adjust(left=.025,right=.975,top=.88,bottom=.15,wspace=.10,hspace=.50)
fig.suptitle('Силовая турбина • СА и РК в трёх сечениях',fontsize=20,y=.975)
fig.text(.5,.925,'Корень РК — последний вариант с более полной нижней частью. Все сечения в одном масштабе.',ha='center',fontsize=12)
allcurves=[]
for i,(ax,row) in enumerate(zip(axs.flat,rows)):
 scale=row['scale'];src=old[i]['curves']
 if i==3:
  scale=1.;src=json.loads((HERE/'curves.json').read_text(encoding='utf8'))
  row.update(chord_mm=float(np.linalg.norm(fit['p']['te'])),gamma_deg=fit['v'][5],diameter_le_mm=2*fit['p']['r_le_mm'],diameter_te_mm=2*fit['p']['r_te_mm'],max_thickness_mm=root_result['max_diameter_mm'],max_circle_center_mm=root_result['center_mm'],status='geometric_trial_changed_inlet_tangents')
 curves=[Curve(np.array(z['points_mm'])*scale) if z['type']=='bezier' else Arc(np.array(z['center_mm'])*scale,z['radius_mm']*scale,z['start_rad'],z['end_rad']) for z in src]
 poly=Polygon(trace(curves,1500));assert poly.is_valid
 gap=poly.distance(translate(poly,yoff=row['pitch_mm']));row['measured_gap_mm']=gap
 sign=1 if i<3 else -1
 z=trace(curves,500);ax.fill(sign*z[:,1],-z[:,0],color='#e5f0f7')
 for c in curves:
  z=c.trace(np.linspace(0,1,700));ax.plot(sign*z[:,1],-z[:,0],color='#17649a',lw=1.8)
 center=row['max_circle_center_mm'];ax.add_patch(plt.Circle((sign*center[1],-center[0]),row['max_thickness_mm']/2,fill=False,color='#188b70',lw=1))
 ax.set_aspect('equal');ax.set_xlim(-13,13);ax.set_ylim(-17,2);ax.axis('off')
 ax.set_title(f"{'СА' if i<3 else 'РК'} — {row['section']}",fontsize=14)
 ax.text(.5,-.02,f"bₐ = {row['ba_mm']:.3f} мм; b = {row['chord_mm']:.3f} мм; γ = {row['gamma_deg']:.2f}°\nDmax = {row['max_thickness_mm']:.3f} мм; кромки Ø{row['diameter_le_mm']:.3f} / Ø{row['diameter_te_mm']:.3f} мм\nШаг = {row['pitch_mm']:.3f} мм; просвет = {gap:.3f} мм",transform=ax.transAxes,ha='center',va='top',fontsize=10,linespacing=1.6)
 allcurves.append(dict(row=row,curves=[dict(type='bezier',points_mm=c.points.tolist()) if isinstance(c,Curve) else dict(type='arc',center_mm=c.center.tolist(),radius_mm=c.radius,start_rad=c.start,end_rad=c.end) for c in curves]))
fig.text(.025,.055,'Корень РК: центр окружности на 3,084 мм от входа; Ø3,718 мм. Остальные пять профилей — прежние.',fontsize=11)
fig.text(.025,.025,'Геометрические эскизы: входные касательные корня РК изменены; горла требуют согласования с расчётом.',fontsize=11,color='#98401f')
fig.savefig(out/'six_sections.png',dpi=180,bbox_inches='tight',pad_inches=.2)
fig.savefig(out/'six_sections.svg',bbox_inches='tight',pad_inches=.2)
(out/'sections.json').write_text(json.dumps(allcurves,ensure_ascii=False,indent=2),encoding='utf8')
print(out.resolve())
