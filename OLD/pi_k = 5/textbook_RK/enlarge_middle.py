from probe import *
from scipy.optimize import least_squares,minimize_scalar
from shapely.geometry import Point
from shapely.ops import nearest_points
import hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
source=json.loads((HERE/'parameters.json').read_text(encoding='utf8'))
p=source['sections'][1];old=build(p)
out=HERE/'middle_thicker';out.mkdir(exist_ok=True)
before=hashlib.sha256((HERE.parent/'turbine_manual_calculator.ipynb').read_bytes()).hexdigest()
C=np.array(p['thickness_center_mm']);R=.7;target=p['target_throat_mm']
ts=[minimize_scalar(lambda t:np.linalg.norm(evaluate(old[key],np.array([t]))[0]-C),bounds=(0,1),method='bounded').x for key in ['s','pr']]
def elevate(cp):
 return np.array([sum((math.comb(3,k)*math.comb(2,i-k)/math.comb(5,i)*cp[k] for k in range(4) if 0<=i-k<=2),np.zeros(2)) for i in range(6)])
def flexible(z):
 g=build(p)
 for i,key in enumerate(['s','pr']):
  cp=elevate(old[key]);cp[2:4]+=np.array(z[i*4:i*4+4]).reshape(2,2);g[key]=cp
 def arc(c,r,angles,N):
  t=np.linspace(*angles,N);return c+r*np.column_stack([np.cos(t),np.sin(t)])
 def contour(N=500):return np.concatenate([evaluate(g['s'],np.linspace(0,1,N)),arc(g['C2'],p['r2'],g['te_angles'],N//2),evaluate(g['pr'],np.linspace(1,0,N)),arc(g['C1'],p['r1'],g['le_angles'],N//2)])
 g['contour']=contour
 return g
def residual(z):
 g=flexible(z[:8]);s,pr=g['s'],g['pr'];S=evaluate(s,np.array([z[8]]))[0];P=evaluate(pr,np.array([z[9]]))[0]
 ds=evaluate(5*np.diff(s,axis=0),np.array([z[8]]))[0];dp=evaluate(5*np.diff(pr,axis=0),np.array([z[9]]))[0]
 ds/=np.linalg.norm(ds);dp/=np.linalg.norm(dp)
 poly=Polygon(g['contour'](600));gap=poly.distance(translate(poly,yoff=p['pitch']))
 return np.r_[S+P-2*C,np.linalg.norm(S-C)-R,np.dot(S-C,ds),np.dot(P-C,dp),gap-target,1e-5*z[:8]]
sol=least_squares(residual,np.r_[[0.]*8,ts],bounds=([-3.]*8+[.01,.01],[3.]*8+[.99,.99]),max_nfev=1000,xtol=1e-12,ftol=1e-12,gtol=1e-12)
print('residual',sol.fun,'handles',sol.x[:4],flush=True)
assert max(abs(sol.fun))<1e-4
g=flexible(sol.x[:8]);poly=Polygon(g['contour'](6000));assert poly.is_valid
gap=poly.distance(translate(poly,yoff=p['pitch']));assert abs(gap-target)<.0001
mic=maximum_inscribed_circle(poly,tolerance=1e-6)
assert abs(2*mic.length-1.4)<.001
assert np.linalg.norm(np.array(mic.coords[0])-C)<.002
assert Point(C).distance(poly.boundary)>R-1e-5
for key in ['s','pr']:
 for inds in [(0,1),(-2,-1)]:
  a=old[key][inds[1]]-old[key][inds[0]];b=g[key][inds[1]]-g[key][inds[0]]
  np.testing.assert_allclose(a/np.linalg.norm(a),b/np.linalg.norm(b),atol=1e-10)
 # Check that fitting has not introduced an inflection or reverse axial travel.
 cp=g[key];t=np.linspace(0,1,1001);v=evaluate(5*np.diff(cp,axis=0),t);a=evaluate(20*np.diff(cp,n=2,axis=0),t)
 assert np.min(v[:,0])>0
 curvature_sign=v[:,0]*a[:,1]-v[:,1]*a[:,0]
 assert np.max(curvature_sign)<1e-8
results=dict(section='РК среднее',source='textbook_RK/parameters.json',diameter_before_mm=p['maximum_thickness_mm'],diameter_after_mm=2*mic.length,center_before_mm=C.tolist(),center_after_mm=list(mic.coords[0]),area_before_mm2=p['area_mm2'],area_after_mm2=poly.area,throat_before_mm=p['throat_mm'],throat_after_mm=gap,pitch_mm=p['pitch'],chord_mm=p['chord_mm'],thickness_ratio=2*mic.length/p['chord_mm'],flow=p['flow'],control_offsets_mm=sol.x[:8].tolist(),note='Smooth quintic contour adjustment at fixed end positions and tangents; zero incidence/deviation assumption retained.')
(out/'parameters.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
(out/'geometry.json').write_text(json.dumps(dict(suction_bezier_mm=g['s'].tolist(),pressure_bezier_mm=g['pr'].tolist(),leading_center_mm=g['C1'].tolist(),trailing_center_mm=g['C2'].tolist(),leading_radius_mm=p['r1'],trailing_radius_mm=p['r2'],leading_arc_rad=g['le_angles'],trailing_arc_rad=g['te_angles']),indent=2),encoding='utf8')
fig,ax=plt.subplots(figsize=(11,7))
for off in [0,p['pitch']]:
 z=g['contour'](2500);ax.fill(-z[:,1]+off,-z[:,0],color='#e5f0f7');ax.plot(-z[:,1]+off,-z[:,0],color='#17649a',lw=2)
 z=old['contour'](2000);ax.plot(-z[:,1]+off,-z[:,0],color='.6',lw=.9,ls='--')
 ax.add_patch(plt.Circle((-C[1]+off,-C[0]),R,fill=False,color='#188b70',lw=1.5))
 ax.add_patch(plt.Circle((-C[1]+off,-C[0]),p['maximum_thickness_mm']/2,fill=False,color='.6',lw=.8,ls='--'))
 ax.plot(-C[1]+off,-C[0],'+',color='#188b70',ms=6)
z=g['contour'](3000);display_poly=Polygon(np.column_stack([-z[:,1],-z[:,0]]))
a,b=nearest_points(display_poly,translate(display_poly,xoff=p['pitch']))
ax.plot([a.x,b.x],[a.y,b.y],ls='--',color='#c66523',lw=1.2)
ax.text((a.x+b.x)/2+.2,(a.y+b.y)/2,f'Горло {gap:.3f} мм',color='#9b4b17',fontsize=10)
ax.annotate('',xy=(0,1),xytext=(p['pitch'],1),arrowprops=dict(arrowstyle='<->'))
ax.text(p['pitch']/2,1.3,f"Шаг t = {p['pitch']:.3f} мм",ha='center',fontsize=11)
ax.set_aspect('equal');ax.set_xlim(-2,19);ax.set_ylim(-9.5,2);ax.grid(alpha=.2)
ax.set_xlabel('Окружная координата, мм');ax.set_ylabel('Осевая координата, мм');ax.set_title('Среднее сечение РК • максимальная окружность Ø1,40 мм',fontsize=16,pad=20)
fig.text(.5,.085,f"Dmax: {p['maximum_thickness_mm']:.3f} → {2*mic.length:.3f} мм; площадь: {p['area_mm2']:.3f} → {poly.area:.3f} мм²",ha='center',fontsize=11)
fig.text(.5,.05,'Кромки, положение центра, шаг и входные/выходные касательные сохранены. Серый пунктир — прежний контур.',ha='center',fontsize=10)
fig.text(.5,.015,'Треугольники не изменены. Первый расчётный эскиз: нулевые поправки на угол атаки и отставание.',ha='center',fontsize=9,color='#98401f')
fig.tight_layout(rect=(0,.13,1,1));fig.savefig(out/'RK_middle_thicker.png',dpi=180,bbox_inches='tight',pad_inches=.2)
fig.savefig(out/'RK_middle_thicker.svg',bbox_inches='tight',pad_inches=.2)
assert hashlib.sha256((HERE.parent/'turbine_manual_calculator.ipynb').read_bytes()).hexdigest()==before
print(json.dumps(results,ensure_ascii=False,indent=2))
