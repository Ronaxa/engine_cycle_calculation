from pathlib import Path
import sys
import numpy as np
from scipy.optimize import newton,brentq
from shapely import Polygon, maximum_inscribed_circle
from shapely.affinity import translate
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parent/'ST_SA4_RK_A'))
import model
from modules.geometry.vinogradov import construct,analytic_walls
from modules.geometry.profiles import channel_geometry
def build(ba,g,w,k,tw=7,i=4):
 p=model.spec(i).copy()
 p.update(bax=ba/1000,trailing_wedge_deg=tw)
 f=lambda x:construct(p,g,w,x,k)
 a=newton(lambda x:f(x).angle-p['beta_out_actual_flow'],16.,tol=1e-9)
 return f(a)
def stats(s):
 b=s.blade
 return np.round([1e6*s.area,b.metadata['chord_m']*1e3,s.spec.outlet_metal_deg,b.metadata['throat_m']*1e3,*[a.radius*1000 for a in b.pressure.segments]],3)
from modules.dxf.profiles import edge_chord,profile_metal_edges,split_profile
import pandas as pd
def candidate(ba,w,tw,k=None):
    g=brentq(lambda g: build(ba,g,w,2,tw).spec.outlet_metal_deg-16.35,32,41)
    if k is None:
        k=brentq(lambda k:build(ba,g,w,k,tw).area-1.5*model.build_section(0).area,1.,15.)
    return build(ba,g,w,k,tw)
def check(s,i=4):
    p=model.spec(i).copy()
    a=s.spec
    tol=a.axial_width_m/160**2
    su,pr=analytic_walls(s,tol)
    gap=s.blade.metadata['throat_m']
    p.update(bax=a.axial_width_m,kind='СА',te=2*p['rTE'],suction=su,pressure=pr,polygon=np.vstack((su,pr[-2::-1])),discretization_error_m=tol,throat_vinogradov_m=gap,throat_book_contacts=s.contacts,beta_out_flow=p['beta_out_actual_flow'],beta_out_metal=a.outlet_metal_deg,vinogradov_section=s,trailing_wedge_deg=a.trailing_wedge_deg)
    ch=channel_geometry(p,p['pitch'],p['height_in'],p['height_out'])
    xy=s.blade.contour(1601)*1000
    poly=Polygon(xy)
    mic=maximum_inscribed_circle(poly,tolerance=.00001)
    b,gamma=edge_chord(profile_metal_edges(p)[0])
    assert poly.is_valid and abs(poly.area-1e6*s.area)<.001
    assert min(arc.start_angle-arc.end_angle for arc in s.blade.pressure.segments)>0
    assert ch['geometry_valid'] and ch['minimum_clearance_m']>=gap-2*tol and abs(ch['angle_error_deg'])<1e-6
    return dict(area=s.area*1e6,ratio=s.area/model.build_section(0).area,b=b,ba=p['bax']*1000,t_b=1000*p['pitch']/b,calc_t_b=p['pitch']/s.blade.metadata['chord_m'],gamma=gamma,D=2*mic.length,throat=1000*gap,angle=ch['throat_angle_deg'],metal=a.outlet_metal_deg,expansion_pct=ch['max_reduced_expansion']*100,AB=a.stagger_deg,wedge=s.wedge,tw=a.trailing_wedge_deg,k=s.blade.metadata['biarc_tangent_distance_ratio']),xy,np.array(mic.coords[0]),p
def options():
    return [model.build_section(4),candidate(11.25,55,8,6),candidate(12.5,52,8),candidate(13.25,43,7)]

def export(variant="C"):
    import ezdxf
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    choices=options()
    sections=[model.build_section(i) for i in range(3)]
    if variant=="C":
        sections.extend([build(12.25,39,40,2,7,3),choices[3]])
    elif variant=="B":
        sections.extend([build(11.875,38.5,45,2.5,7.5,3),choices[2]])
    else:
        raise ValueError(variant)
    doc=ezdxf.new('R2010',units=4)
    space=doc.modelspace()
    def get(s,i):
        r,xy,c,p=check(s,i)
        poly=Polygon(xy)
        r['min_gap']=poly.distance(translate(poly,yoff=1000*p['pitch']))
        assert abs(r['min_gap']-r['throat'])<.0001
        return r,xy,c,p
    data=[get(s,4) for s in choices]
    rows=[]
    for i,s in enumerate(sections):
        r,xy,c,p=get(s,i)
        rows.append(dict(span_pct=i*25,**r))
        layer=f'SA_{i*25}'
        doc.layers.add(layer,color=[5,4,3,2,1][i])
        for v in split_profile(p)[0].values():
            x,y=v['controls'].T
            space.add_rational_spline(np.column_stack((y,-x,np.zeros(len(x)))).tolist(),v['weights'].tolist(),degree=2,knots=v['knots'].tolist(),dxfattribs={'layer':layer})
    doc.saveas(folder/f'SA_{variant}.dxf')
    reload=ezdxf.readfile(folder/f'SA_{variant}.dxf')
    assert len(reload.modelspace())==10 and not reload.audit().errors
    pd.DataFrame(rows).to_csv(folder/f'SA_{variant}.csv',index=False)
    if variant=="C":
        for i,row in enumerate(rows):
            a,b=[np.array(list(e.flattening(.0001)))[:,:2] for e in list(reload.modelspace())[2*i:2*i+2]]
            assert np.allclose(a[[0,-1]],b[[0,-1]])
            assert abs(Polygon(np.vstack([a,b[::-1]])).area-row['area'])<.001
        fig,axes=plt.subplots(1,3,figsize=(13,4.7))
        fig.subplots_adjust(left=.025,right=.975,top=.79,bottom=.18,wspace=.07)
        fig.text(.04,.90,'СА силовой турбины    /    Вариант В',fontsize=19,weight='bold',color='#192f45')
        for ax,i,title in zip(axes,[2,3,4],['Среднее сечение','75 % высоты','Периферия']):
            r,xy,c,p=get(sections[i],i)
            ax.set(aspect='equal',xlim=(-19,2),ylim=(-14.5,1))
            ax.axis('off')
            ax.fill(xy[:,1],-xy[:,0],fc='#ece5f6',ec='#63448a',lw=2)
            ax.add_patch(Circle((c[1],-c[0]),r['D']/2,fill=False,color='#8867ab',lw=1))
            ax.plot(c[1],-c[0],'+',color='#8867ab')
            ax.text(.03,.94,title,transform=ax.transAxes,fontsize=13,weight='bold',color='#192f45')
            ax.text(.03,.79,f"{r['area']:.2f} мм²".replace('.',','),transform=ax.transAxes,fontsize=15,color='#63448a')
            ax.text(.03,-.12,f"b = {r['b']:.2f} мм     bₐ = {r['ba']:.2f} мм".replace('.',','),transform=ax.transAxes,fontsize=12,color='#192f45')
        fig.savefig(folder/'SA_C.png',dpi=155)
        return
    pd.DataFrame([d[0] for d in data],index=['original','A','B','C']).to_csv(folder/'variants.csv')
    fig,axes=plt.subplots(1,4,figsize=(16,5.25))
    fig.subplots_adjust(left=.018,right=.982,wspace=.065,bottom=.228,top=.76)
    ink='#172e44'
    fig.text(.028,.905,'Сопловой аппарат СТ   /   Периферийное сечение',fontsize=20,weight='bold',color=ink)
    fig.text(.028,.834,'Один масштаб   •   Площадь у втулки 32,49 мм²   •   Пунктиром показан исходный контур',fontsize=12,color='#516779')
    fmt=lambda x:f'{x:.2f}'.replace('.',',')
    for j,(ax,(r,xy,c,p)) in enumerate(zip(axes,data)):
        col=['#617688','#386bab','#007565','#795b98'][j]
        ax.set(aspect='equal',xlim=(-18.6,1.8),ylim=(-14.4,1.2))
        ax.axis('off')
        ax.fill(xy[:,1],-xy[:,0],fc=col+'26',ec=col,lw=1.8)
        if j:
            old=data[0][1]
            ax.plot(old[:,1],-old[:,0],color='#7b8795',ls=(0,(4,3)),lw=1)
        ax.add_patch(Circle((c[1],-c[0]),r['D']/2,fill=False,color=col,lw=1))
        ax.plot(c[1],-c[0],'+',ms=6,color=col)
        def label(y,t,size,**kw):ax.text(.045,y,t,transform=ax.transAxes,fontsize=size,**kw)
        label(1.02,['Исходный','А   /   Прежняя ширина','Б   /   Компактный','В   /   Удлинённый'][j],13,color=col,weight='bold')
        label(.81,fmt(r['ratio'])+' ×',20,color=col,weight='bold')
        label(.685,fmt(r['area'])+' мм²',12,color=ink)
        label(-.075,'Хорда  '+fmt(r['b'])+' мм',12,color=ink,weight='bold')
        label(-.20,'Осевая ширина  '+fmt(r['ba'])+' мм',11,color=ink)
        label(-.32,'Макс. толщина  '+fmt(r['D'])+' мм',11,color=ink)
    fig.savefig(folder/'compare.png',dpi=150)
if __name__=='__main__':export()
