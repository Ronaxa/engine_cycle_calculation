import os,sys,json,math
from pathlib import Path
for name in ['codex_wang_deps','codex_turbine_scipy']:
    sys.path.insert(0,str(Path(os.environ['TEMP'])/name))
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'wang_profiles'))
from profiles import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def build(fit):
    p=fit['p'];v=fit['v']
    a,d,b,e,h,ts,tp,us,up,tt,ra,fa=reference_geometry(p)
    if fit.get('red_contour'):
        # Geometric trial: keep the original suction contact; make the
        # pressure-side leading-edge tangent axial to remove the neck.
        tp=tangent(0.)
        c1=np.array(p['le'])+[p['r_le_mm'],0.]
        d=c1-p['r_le_mm']*normal(tp)
        fa[0]=Arc(c1,p['r_le_mm'],-np.pi/2,-np.pi)
        ts=tangent(65.)
        a=c1+p['r_le_mm']*normal(ts)
        fa[1]=Arc(c1,p['r_le_mm'],-np.pi,np.deg2rad(65)-1.5*np.pi)
    cp=controls(a,h,ts,tt,v[:2]);pr=controls(d,e,tp,up,v[2:4])
    d1=3*(cp[3]-cp[2]);d2=6*(cp[3]-2*cp[2]+cp[1])
    return [Curve(cp),quartic_tail(h,b,tt,us,cross(d1,d2)/np.linalg.norm(d1)**3)]+ra+[Curve(pr).reverse()]+fa

fits=[json.loads((HERE.parent/'root_RK_full_trial/fit.json').read_text(encoding='utf8')),json.loads((HERE/'fit.json').read_text(encoding='utf8'))]
fits[1]['red_contour']=True
fits[1]['v'][:4]=[.65,1.0719207837922493,.50,.57]
(HERE/'fit.json').write_text(json.dumps(fits[1],ensure_ascii=False,indent=2),encoding='utf8')
fig,axs=plt.subplots(1,2,figsize=(11,9))
plt.rcParams['font.family']='DejaVu Sans'
fig.subplots_adjust(top=.84,bottom=.22,wspace=.15)
results=[]
for i,(ax,fit) in enumerate(zip(axs,fits)):
    cc=build(fit);p=fit['p'];poly=Polygon(trace(cc,3000))
    assert poly.is_valid
    mic=maximum_inscribed_circle(poly,tolerance=1e-6);center=np.array(mic.coords[0]);R=mic.length
    gap=poly.distance(translate(poly,yoff=p['pitch_mm']))
    assert gap>0
    for c in cc:
        z=c.trace(np.linspace(0,1,1000));ax.plot(-z[:,1],-z[:,0],color='#17649a',lw=2)
    z=np.array(poly.exterior.coords);ax.fill(-z[:,1],-z[:,0],color='#d8eaf3',alpha=.6)
    ax.add_patch(plt.Circle((-center[1],-center[0]),R,fill=False,color='#188b70',lw=1.2))
    ax.axhline(0,color='.8',lw=.8);ax.axhline(-11.4,color='.8',lw=.8)
    ax.set_aspect('equal');ax.set_xlim(-4,11);ax.set_ylim(-12,1)
    ax.set_title('Предыдущий вариант' if i==0 else 'По красному контуру — пробный вариант',fontsize=12)
    ax.set_xlabel('Окружная координата, мм');ax.set_ylabel('Осевая координата, мм');ax.grid(alpha=.15)
    ax.text(.5,-.13,f'Площадь = {poly.area:.2f} мм²; Dmax = {2*R:.3f} мм\nЦентр: {center[0]:.3f} мм от входа ({center[0]/11.4:.3f} bₐ)\nγ = {fit["v"][5]:.2f}°; просвет = {gap:.3f} мм',transform=ax.transAxes,ha='center',va='top',fontsize=11)
    results.append(dict(area_mm2=poly.area,max_diameter_mm=2*R,center_mm=center.tolist(),gap_mm=gap,gamma_deg=fit['v'][5]))
    if i==1:
        serial=[dict(type='bezier',points_mm=c.points.tolist()) if isinstance(c,Curve) else dict(type='arc',center_mm=c.center.tolist(),radius_mm=c.radius,start_rad=c.start,end_rad=c.end) for c in cc]
        (HERE/'curves.json').write_text(json.dumps(serial,indent=2),encoding='utf8')
fig.suptitle('Корень РК: плавный верх профиля без выемки',fontsize=18,y=.96)
fig.text(.5,.91,'bₐ = 11,4 мм; входная кромка Ø0,798 мм; шаг сохранён',ha='center',fontsize=12)
fig.text(.5,.07,'Входные касательные изменены: спинка 48,83° → 25°; корытце 58,83° → 90° к фронту. Геометрический эскиз.',ha='center',fontsize=10,color='#914523')
fig.savefig(HERE/'root_full_comparison.png',dpi=180)
(HERE/'comparison.json').write_text(json.dumps(results,indent=2),encoding='utf8')
print(json.dumps(results,indent=2));print('area increase percent',100*(results[1]['area_mm2']/results[0]['area_mm2']-1))


