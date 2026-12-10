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
    cp=controls(a,h,ts,tt,v[:2]);pr=controls(d,e,tp,up,v[2:4])
    d1=3*(cp[3]-cp[2]);d2=6*(cp[3]-2*cp[2]+cp[1])
    pressure=[Curve(pr)]
    if p['r_le_mm']>.6:
        # Local quintic transition: exact tangent and curvature continuity
        # from circular leading edge into the existing pressure surface.
        t=.28
        levels=[pr]
        for _ in range(3): levels.append((1-t)*levels[-1][:-1]+t*levels[-1][1:])
        tail=np.array([levels[3][0],levels[2][-1],levels[1][-1],levels[0][-1]])
        end=tail[0]
        ve=Curve(3*np.diff(pr,axis=0)).trace(np.array([t]))[0]*t
        ae=Curve(6*np.diff(pr,n=2,axis=0)).trace(np.array([t]))[0]*t*t
        vs=tp*1.1;ac=normal(tp)*(1.1**2/p['r_le_mm'])
        q=np.zeros((6,2));q[0]=d;q[1]=d+vs/5;q[2]=ac/20+2*q[1]-q[0]
        q[5]=end;q[4]=end-ve/5;q[3]=ae/20+2*q[4]-q[5]
        pressure=[Curve(q),Curve(tail)]
        np.testing.assert_allclose(cross(vs,ac)/np.linalg.norm(vs)**3,1/p['r_le_mm'])
    return [Curve(cp),quartic_tail(h,b,tt,us,cross(d1,d2)/np.linalg.norm(d1)**3)]+ra+[c.reverse() for c in pressure[::-1]]+fa

fits=[json.loads((HERE.parent/'root_RK_full_trial/fit.json').read_text(encoding='utf8')),json.loads((HERE/'fit.json').read_text(encoding='utf8'))]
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
    ax.set_title('Предыдущий вариант' if i==0 else 'Увеличенная входная кромка',fontsize=12)
    ax.set_xlabel('Окружная координата, мм');ax.set_ylabel('Осевая координата, мм');ax.grid(alpha=.15)
    ax.text(.5,-.13,f'Площадь = {poly.area:.2f} мм²; Dmax = {2*R:.3f} мм\nЦентр: {center[0]:.3f} мм от входа ({center[0]/11.4:.3f} bₐ)\nγ = {fit["v"][5]:.2f}°; просвет = {gap:.3f} мм',transform=ax.transAxes,ha='center',va='top',fontsize=11)
    results.append(dict(area_mm2=poly.area,max_diameter_mm=2*R,center_mm=center.tolist(),gap_mm=gap,gamma_deg=fit['v'][5]))
    if i==1:
        serial=[dict(type='bezier',points_mm=c.points.tolist()) if isinstance(c,Curve) else dict(type='arc',center_mm=c.center.tolist(),radius_mm=c.radius,start_rad=c.start,end_rad=c.end) for c in cc]
        (HERE/'curves.json').write_text(json.dumps(serial,indent=2),encoding='utf8')
fig.suptitle('Корень РК: сглаживание входной кромки',fontsize=18,y=.96)
fig.text(.5,.91,'bₐ = 11,4 мм; расчётные углы и шаг сохранены; входная кромка увеличена',ha='center',fontsize=12)
fig.text(.5,.07,'Пробный профиль; радиус входной кромки 0,65 мм вместо 0,399 мм.',ha='center',fontsize=10,color='#914523')
fig.savefig(HERE/'root_full_comparison.png',dpi=180)
(HERE/'comparison.json').write_text(json.dumps(results,indent=2),encoding='utf8')
print(json.dumps(results,indent=2));print('area increase percent',100*(results[1]['area_mm2']/results[0]['area_mm2']-1))

