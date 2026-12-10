import json,sys,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import ezdxf
from ezdxf import zoom
from shapely.geometry import Polygon,Point
from shapely.affinity import translate
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'wang_profiles'))
from profiles import Curve,Arc,controls,reference_geometry,quartic_tail,cross,trace
fit=json.loads((HERE/'fit.json').read_text(encoding='utf8'));p=fit['p'];v=fit['v']
a,d,b,e,h,ts,tp,us,up,tt,ra,fa=reference_geometry(p)
cp=controls(a,h,ts,tt,v[:2]);pr=controls(d,e,tp,up,v[2:4])
v1=3*(cp[3]-cp[2]);v2=6*(cp[3]-2*cp[2]+cp[1]);k=cross(v1,v2)/np.linalg.norm(v1)**3
cc=[Curve(cp),quartic_tail(h,b,tt,us,k)]+ra+[Curve(pr).reverse()]+fa
C=np.array(fit['circle_center']);R=fit['circle_radius'];poly=Polygon(trace(cc,3000))
assert poly.is_valid and poly.contains(Point(C))
assert Point(C).distance(poly.boundary)>R-1e-5
assert abs(poly.distance(translate(poly,yoff=p['pitch_mm']))-p['throat_mm'])<1e-4
# Exact G2 join at the throat.
u=cc[0].points;w=cc[1].points
d1=3*(u[-1]-u[-2]);d2=6*(u[-1]-2*u[-2]+u[-3]);e1=4*(w[1]-w[0]);e2=12*(w[2]-2*w[1]+w[0])
np.testing.assert_allclose(d1/np.linalg.norm(d1),e1/np.linalg.norm(e1),atol=1e-10)
np.testing.assert_allclose(cross(d1,d2)/np.linalg.norm(d1)**3,cross(e1,e2)/np.linalg.norm(e1)**3,atol=1e-10)
# CAD retains exact Bezier segments and circular arcs.
doc=ezdxf.new('R2010',units=4);ms=doc.modelspace()
for layer,color in [('PROFILE',7),('NEIGHBOR',8),('CIRCLES',3),('CONSTRUCTION',4),('NOTES',7)]:doc.layers.new(layer,dxfattribs={'color':color})
def xy(a):a=np.asarray(a);return np.stack([-a[...,1],-a[...,0]],axis=-1)
for c in cc:
 if isinstance(c,Curve):
  z=xy(c.points);ent=ms.add_open_spline(np.column_stack([z,np.zeros(len(z))]),degree=len(z)-1,dxfattribs={'layer':'PROFILE'})
 else:
  ctr=xy(c.center);z=xy(c.trace(np.array([0.,1.])))-ctr;ang=np.rad2deg(np.arctan2(z[:,1],z[:,0]))
  if -(c.end-c.start)<0:ang=ang[::-1]
  ent=ms.add_arc(ctr,c.radius,*ang,dxfattribs={'layer':'PROFILE'})
 clone=ent.copy();clone.dxf.layer='NEIGHBOR';clone.translate(p['pitch_mm'],0,0);ms.add_entity(clone)
ms.add_circle(xy(C),R,dxfattribs={'layer':'CIRCLES'})
ms.add_line(xy(p['le']),xy(p['te']),dxfattribs={'layer':'CONSTRUCTION'})
ms.add_text('RK root: ba=11.4; gamma=51.1169; Z=36',dxfattribs={'layer':'NOTES','height':.7}).set_placement((-2,2))
zoom.extents(ms);path=HERE/'RK_root_smooth.dxf';doc.saveas(path)
reread=ezdxf.readfile(path);assert not reread.audit().errors
for c,ent in zip(cc,reread.modelspace().query('*[layer=="PROFILE"]')):
 exp=xy(c.trace(np.linspace(0,1,25)))
 got=np.array(list(ent.construction_tool().points(np.linspace(0,1,25))))[:,:2] if isinstance(c,Curve) else np.array(list(ent.vertices(list(ent.angles(25)))))[:,:2]
 if np.linalg.norm(got[-1]-exp[0])<np.linalg.norm(got[0]-exp[0]):got=got[::-1]
 np.testing.assert_allclose(got,exp,atol=1e-7)
serial=[]
for c in cc:
 serial.append(dict(type='bezier',points_mm=c.points.tolist()) if isinstance(c,Curve) else dict(type='arc',center_mm=c.center.tolist(),radius_mm=c.radius,start_rad=c.start,end_rad=c.end))
(HERE/'curves.json').write_text(json.dumps(serial,indent=2),encoding='utf8')
# Compare with last width-scaled root using identical axes.
old=json.loads((HERE.parent/'blade_sections_complete_022/wang_curves.json').read_text(encoding='utf8'))[3]['curves'];oldcs=[];scale=11.4/16.1461
for z in old:
 oldcs.append(Curve(np.array(z['points_mm'])*scale) if z['type']=='bezier' else Arc(np.array(z['center_mm'])*scale,z['radius_mm']*scale,z['start_rad'],z['end_rad']))
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42})
fig,axs=plt.subplots(1,2,figsize=(11.69,8.27));fig.subplots_adjust(left=.07,right=.97,top=.82,bottom=.23,wspace=.18)
for i,(ax,curves) in enumerate(zip(axs,[oldcs,cc])):
 for c in curves:
  z=xy(c.trace(np.linspace(0,1,500)));ax.plot(z[:,0],z[:,1],color='#8a969f' if i==0 else '#17649a',lw=2)
 ctr=np.array([2.508,1.3912809546674405*scale]) if i==0 else C
 ax.add_patch(plt.Circle(xy(ctr),R,fill=False,color='#188b70',lw=1.3));ax.plot(*xy(ctr),'+',color='#188b70')
 ax.axhline(0,color='#c4ccd1',lw=.8);ax.axhline(-11.4,color='#c4ccd1',lw=.8)
 ax.set_aspect('equal');ax.set_xlim(-4,11);ax.set_ylim(-12.2,1.2);ax.grid(alpha=.15)
 ax.set_title('Прежний контур\nγ = 79,85°; b = 11,581 мм' if i==0 else f"Новый вариант\nγ = {v[5]:.2f}°; b = {np.linalg.norm(p['te']):.3f} мм",fontsize=13)
 ax.set_xlabel('Окружная координата, мм');ax.set_ylabel('Осевая координата, мм')
fig.suptitle('Корень РК • исправление формы при прежних треугольниках',fontsize=17,y=.965)
fig.text(.5,.91,'bₐ = 11,400 мм • β₁ = 56,012° • β₂ = 32,628° • β₁л = 58,834° • β₂л = 34,049°',ha='center',fontsize=11)
fig.text(.5,.165,f"Новый профиль: t = {p['pitch_mm']:.3f} мм; Z = 36; горло = {p['throat_mm']:.3f} мм",ha='center',fontsize=12)
fig.text(.5,.13,f"Окружность Ø{2*R:.3f} мм: {C[0]:.3f} мм от входной плоскости; {C[1]:.3f} мм влево от центра входной кромки",ha='center',fontsize=11)
fig.text(.5,.095,f"Кромки сохранены из последнего эскиза: Ø{2*p['r_le_mm']:.3f} / Ø{2*p['r_te_mm']:.3f} мм",ha='center',fontsize=11)
fig.text(.5,.04,'Геометрия проверена. Это вариант для согласования; потери и прочность повторно не рассчитаны.',ha='center',fontsize=10,color='#914523')
fig.savefig(HERE/'RK_root_comparison.png',dpi=180);fig.savefig(HERE/'RK_root_comparison.pdf');plt.close(fig)
print('chord',np.linalg.norm(p['te']),'thickness ratio',100*2*R/np.linalg.norm(p['te']))
