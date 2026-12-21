from pathlib import Path
import numpy as np
import pandas as pd
import os,sys,importlib.util
peer=Path(os.environ.get("TURBINIS_CALC",Path(__file__).resolve().parents[3]/'Turbinis-Curs'/'General Calc'))
sys.path.insert(0,str(peer))
from modules.geometry.vinogradov import fit_section
from shapely.geometry import Polygon
from shapely.affinity import translate
base=Path(__file__).resolve().parent
inputs=pd.read_csv(base/'inputs.csv')
def spec(i):
    name,z,q,ti,t,ain,out,g,ba,b=inputs.iloc[i]
    rotor=name=='РК'
    if not rotor: ba=inputs.iloc[2]["bₐ, мм"]  # Постоянная осевая ширина СА по среднему сечению
    return dict(bax=ba/1000,beta_in_metal=ain,beta_out_actual_flow=out,pitch=t/1000,
                rLE=(1.1-.006*q if rotor else .7)/1000,rTE=np.interp(q,[0,50,100],[.79,.67,.54])/2000,
                trailing_wedge_deg=5 if rotor else 7,height_in=.0166 if rotor else .0167,height_out=.0182 if rotor else .017)

# Stagger and inlet wedge in degrees. Chosen to fit the pitch and throat
# and to keep the circular pressure side inside the passage.
stagger=inputs['γ, °'].tolist()
wedges=[43]*5+[30,28,26,24,18]

def segment(curve,reverse=False):
    if hasattr(curve,'control_points'):
        pts=curve.control_points*1000
        return dict(type='bezier',points_mm=pts[::-1] if reverse else pts)
    a,b=curve.start_angle,curve.end_angle
    if reverse:a,b=b,a
    return dict(type='arc',center_mm=curve.center*1000,radius_mm=curve.radius*1000,start_rad=a,end_rad=b)

def calculate():
    records=[]; shapes=[]; contours=[]
    for i,(g,w) in enumerate(zip(stagger,wedges)):
        p=spec(i)
        rotor=i>=5
        target=np.interp(i,[5,9],[37.,21.5])*1e-6 if rotor else None
        s=fit_section(p,target,g,w,rotor)
        if i==9:
            from tip_circle import shift
            s=shift(s,p)
        blade=s.blade
        pr=blade.pressure.segments
        su=blade.suction.segments[0]
        le,te=blade.leading_edge,blade.trailing_edge
        assert len(pr)==(4 if i==9 else 2) and len(su.control_points)==3
        curves=[segment(le),segment(su),segment(te),*[segment(e,True) for e in reversed(pr)]]
        controls=[(le,1),(su,1),(te,1),*[(e,-1) for e in reversed(pr)]]
        for (u,m),(v,n) in zip(controls,controls[1:]+controls[:1]):
            e,f=int(m==1),int(n==-1)
            np.testing.assert_allclose(u.evaluate(e),v.evaluate(f),atol=1e-9)
            du,dv=m*u.evaluate(e,1),n*v.evaluate(f,1)
            np.testing.assert_allclose(du/np.linalg.norm(du),dv/np.linalg.norm(dv),atol=1e-7)
        pts=blade.contour(1601)*1000
        solid=Polygon(pts)
        assert solid.is_valid
        pitch=s.spec.pitch_m*1000
        ti=inputs.iloc[i,3]
        gap=blade.metadata['throat_m']*1000
        delta=solid.distance(translate(solid,yoff=pitch))
        inlet_gap=solid.distance(translate(solid,yoff=ti))
        assert abs(delta-gap)<.001 and inlet_gap>0
        assert abs(s.angle-p['beta_out_actual_flow'])<1e-6
        chord=blade.metadata['chord_m']*1000
        assert abs(chord-inputs.iloc[i,9])<1e-6
        assert .7<=ti/chord<=pitch/chord<=.85
        assert abs(solid.area-s.area*1e6)<.002
        if i==9:assert 1.5<=37e-6/s.area<=2.0
        elif rotor:assert abs(s.area-target)<1e-10
        assert abs(solid.bounds[2]-solid.bounds[0]-p['bax']*1000)<.0002
        records.append({'Венец':inputs.iloc[i,0],'Высота %':(i%5)*25,'Z':int(inputs.iloc[i,1]),
            'Ширина мм':p['bax']*1000,'Хорда мм':chord,'Установка':g,
            'Вход по металлу':s.spec.inlet_metal_deg,'Выход по металлу':s.spec.outlet_metal_deg,
            'Выход потока':p['beta_out_actual_flow'],'Угол по горлу':s.angle,
            'Клин вход':w,'Клин выход':s.spec.trailing_wedge_deg,'Отношение касательных':s.ratio if i!=9 else np.nan,
            'Ø вход мм':le.radius*2000,'Ø выход мм':te.radius*2000,'Шаг выход мм':pitch,
            'Горло мм':gap,'Зазор при входном шаге мм':inlet_gap,'Площадь мм²':s.area*1e6,
            'b/t вход':chord/ti,'b/t выход':chord/pitch,'r1/ba':le.radius/p['bax'],'s2/a':te.radius*2000/gap,
            'Отклонение горла мм':delta-gap})
        shapes.append((pts,le.center*1000,te.center*1000,s.contacts*1000))
        contours.append(curves)
    df=pd.DataFrame(records)
    assert df.iloc[:5]['Ширина мм'].nunique()==1
    assert (df.iloc[5:]['Ширина мм'].diff().dropna()<0).all()
    return df,shapes,contours

def export():
    import ezdxf
    df,shapes,contours=calculate()
    df.to_csv(base/'check.csv',index=False,encoding='utf-8-sig',float_format='%.8f')
    print(df[['Венец','Высота %','Ширина мм','Площадь мм²','Установка','Выход по металлу','Горло мм','b/t выход']].round(3))
    sys.path.insert(0,str(base.parent/'six_sections_updated'))
    from export_dxf import add_contour
    doc=ezdxf.new('R2010');doc.units=4
    m=doc.modelspace()
    rows=[]
    for i,edges in enumerate(contours):
        shift=np.array([33*(i%5),-38*(i//5)])
        name=('SA' if i<5 else 'RK')+'_'+str(i%5*25)
        m.add_text(name,height=1.5).set_placement(shift+[0,9])
        add_contour(m,{'curves':edges},lambda arr:np.asarray(arr)+shift,1,'0')
        pts=shapes[i][0]
        rows.append(pd.DataFrame(dict(section=name,x_mm=pts[:,0],y_mm=pts[:,1])))
    pd.concat(rows).to_csv(base/'sections.csv',index=False,float_format='%.8f')
    doc.set_modelspace_vport(height=80,center=(75,-20))
    path=base/'ST_Vinogradov_31_40.dxf'
    doc.saveas(path)
    check=ezdxf.readfile(path)
    assert not check.audit().errors
    assert len(check.modelspace().query('ARC'))==42 and len(check.modelspace().query('SPLINE'))==10
    # Reuse only the plotting routine of the earlier sheet.
    plot=importlib.util.spec_from_file_location('plot_st',base.parent/'st_profiles_31_42'/'profile_st.py')
    plotter=importlib.util.module_from_spec(plot)
    plot.loader.exec_module(plotter)
    plotter.base=base
    # Match the circumferential direction of the KOMPAS sheet.
    shapes=[tuple(arr*[1,-1] for arr in shape) for shape in shapes]
    for cascade in [False,True]:plotter.sheet(df,shapes,cascade)

if __name__=='__main__':export()
