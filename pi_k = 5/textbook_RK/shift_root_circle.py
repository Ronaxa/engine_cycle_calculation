"""Local smooth translation of the thick part; ends and endpoint tangents fixed."""
from probe import *
import hashlib
from shapely.geometry import Point
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
source=json.loads((HERE/'parameters.json').read_text(encoding='utf8'))
p=source['sections'][0];g=build(p)
out=HERE/'root_circle_down_left';out.mkdir(exist_ok=True)
delta=np.array([.15,.15]) # axial downstream / circumferential positive => down/left on sheet
def smooth(t):return t**3*(10+t*(-15+6*t))
def transform(z):
 z=np.asarray(z);x=z[:,0]
 f=np.where(x<2.8,smooth(np.clip((x-.9)/1.9,0,1)),np.where(x<=6.1,1.,1-smooth(np.clip((x-6.1)/2.5,0,1))))
 return z+f[:,None]*delta
old=g['contour'](6000);new=transform(old)
original=Polygon(old);poly=Polygon(new)
assert poly.is_valid and not poly.intersects(translate(poly,yoff=p['pitch']))
center=np.array(p['thickness_center_mm'])+delta;r=p['maximum_thickness_mm']/2
assert poly.contains(Point(center))
assert Point(center).distance(poly.boundary)>r-1e-5
assert poly.buffer(1e-5).covers(Point(center).buffer(r,quad_segs=512))
mic=maximum_inscribed_circle(poly,tolerance=1e-6)
actual_center=np.array(mic.coords[0]);actual_d=2*mic.length
assert np.linalg.norm(actual_center-center)<.002
assert abs(actual_d-2*r)<.002
gap=poly.distance(translate(poly,yoff=p['pitch']))
# The circle arcs and the adjoining endpoint derivatives are unchanged.
for cp in [g['s'],g['pr']]:
 pts=evaluate(cp,np.array([0.,1e-7,1-1e-7,1.]))
 np.testing.assert_allclose(transform(pts),pts,atol=1e-12)
result=dict(source='textbook_RK/parameters.json, root',description='Local C2 smooth deformation of textbook parabolas; not a new flow calculation',requested_shift_axial_circumferential_mm=delta.tolist(),old_center_mm=p['thickness_center_mm'],new_center_mm=actual_center.tolist(),old_diameter_mm=2*r,new_diameter_mm=actual_d,old_area_mm2=original.area,new_area_mm2=poly.area,old_throat_mm=original.distance(translate(original,yoff=p['pitch'])),new_throat_mm=gap,old_beta2_grid_deg=p['beta2_grid_deg'],new_beta2_grid_deg=float(np.degrees(np.arcsin(gap/p['pitch']))),pitch_mm=p['pitch'],flow=p['flow'],blade_inlet_deg=p['b1'],blade_outlet_deg=p['b2'],unchanged_ends=True)
(out/'parameters.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
(out/'contour_sampled_mm.json').write_text(json.dumps(new.tolist()),encoding='utf8')
fig,axs=plt.subplots(1,2,figsize=(11,8));fig.subplots_adjust(left=.07,right=.97,top=.86,bottom=.25,wspace=.15)
for i,(ax,z,C,D,area) in enumerate(zip(axs,[old,new],[p['thickness_center_mm'],actual_center],[2*r,actual_d],[original.area,poly.area])):
 ax.fill(-z[:,1],-z[:,0],color='#e5f0f7');ax.plot(-z[:,1],-z[:,0],color='#17649a',lw=2)
 ax.add_patch(plt.Circle((-C[1],-C[0]),D/2,fill=False,color='#188b70',lw=1.5))
 ax.plot(-C[1],-C[0],'+',color='#188b70',ms=8)
 if i:
  ax.plot(-old[:,1],-old[:,0],color='.65',lw=.8,ls='--')
  ax.annotate('',xy=(-C[1],-C[0]),xytext=(-p['thickness_center_mm'][1],-p['thickness_center_mm'][0]),arrowprops=dict(arrowstyle='->',color='#c66523',lw=1.2))
 ax.set_aspect('equal');ax.set_xlim(-5,5);ax.set_ylim(-12,.8);ax.grid(alpha=.2)
 ax.set_xlabel('Окружная координата, мм');ax.set_ylabel('Осевая координата, мм')
 ax.set_title('Исходный профиль по учебнику' if i==0 else 'Центр на 0,15 мм ниже и левее',fontsize=12)
 ax.text(.5,-.10,f'Центр от входа: {C[0]:.3f} мм\nОкружная координата на листе: {-C[1]:.3f} мм\nØ{D:.3f} мм; площадь {area:.3f} мм²',ha='center',va='top',transform=ax.transAxes,fontsize=10)
fig.suptitle('Корень РК • смещение максимальной вписанной окружности',fontsize=16,y=.965)
fig.text(.5,.91,'bₐ = 11,4 мм; β₁л = 56,012°; β₂л = 32,6277°; кромки и шаг сохранены',ha='center',fontsize=11)
fig.text(.5,.045,f'Горло: {result["old_throat_mm"]:.3f} → {gap:.3f} мм. Треугольники не изменены; локальная коррекция обводов.',ha='center',fontsize=10)
fig.savefig(out/'root_circle_shift.png',dpi=180,bbox_inches='tight',pad_inches=.2)
fig.savefig(out/'root_circle_shift.svg',bbox_inches='tight',pad_inches=.2)
print(json.dumps(result,ensure_ascii=False,indent=2))


