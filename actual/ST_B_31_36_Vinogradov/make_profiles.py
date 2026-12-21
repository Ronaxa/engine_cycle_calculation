from setup_b import *
from shapely import maximum_inscribed_circle
stagger=[47.8,43.6,40,37.5,35,82.24705004892982,67.20149511360026,54.186012509435116,43.690819771862046,35.45322279299899]
wedges=[36,35,36,39,43]+[9.5,25,28,28,26]
widths=[11.25]*5+[12.652604588350021,12.41959984137942,11.87770464219038,10.961386175791565,9.577535384329435]
sections=[par(i,g,widths[i]) for i,g in enumerate(stagger)]
for index in (5,9):
    sections[index][0]["beta_in_flow"]=sections[index][0]["beta_in_metal"]
    sections[index][0]["beta_in_metal"] += 5.0
areas=[35.,33.125,29.25,25.375,21.5]
inputs=pd.DataFrame([row for p,row in sections],columns=['Венец','Z','Высота, %','t вх, мм','t вых, мм','Угол потока вх, °','Угол потока вых, °','γ, °','bₐ, мм','b, мм'])

def spec(i):return sections[i][0]
def segment(curve,reverse=False):
    if hasattr(curve,'control_points'):
        pts=curve.control_points*1000
        return dict(type='bezier',points_mm=pts[::-1] if reverse else pts)
    a,b=curve.start_angle,curve.end_angle
    if reverse:a,b=b,a
    return dict(type='arc',center_mm=curve.center*1000,radius_mm=curve.radius*1000,start_rad=a,end_rad=b)

def build_section(i):
    p=spec(i)
    g,w=stagger[i],wedges[i]
    rotor=i>=5
    target=areas[i-5]*1e-6 if rotor else None
    from tip_circle import shift
    if i==9:
        # Keep the suction tangent and throat of the original 16° wedge.
        from modules.geometry.vinogradov import construct
        seed=fit_section(dict(p,beta_in_metal=p["beta_in_flow"]),target,g,16,True)
        s=construct(p,g,w,seed.spec.outlet_metal_deg,1.)
        return shift(s,p,D=1.95,k2=1.5,smooth=True)
    s=fit_section(p,target,g,w,rotor)
    if i==5:
        s=shift(s,p,D=3.7,k1=4,k2=6,height=5.25)
        assert s.blade.pressure.segments[0].radius > .0014
    if not rotor:
        from modules.geometry.vinogradov import construct
        s=construct(p,g,w,s.spec.outlet_metal_deg,[2.2,1.5,1.3,1.3,1.5][i])
    return s

def calculate():
    records=[]; shapes=[]; contours=[]
    for i,(g,w) in enumerate(zip(stagger,wedges)):
        p=spec(i)
        rotor=i>=5
        target=areas[i-5]*1e-6 if rotor else None
        s=build_section(i)
        blade=s.blade
        pr=blade.pressure.segments
        assert all(0<e.start_angle-e.end_angle<np.pi for e in pr)
        su=blade.suction.segments[0]
        le,te=blade.leading_edge,blade.trailing_edge
        assert len(pr)=={5:4,9:14}.get(i,2) and len(su.control_points)==3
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
        mic=maximum_inscribed_circle(solid,tolerance=0.0001)
        if i in (5,9):
            print("K, C",blade.metadata["K_mm"],blade.metadata["Dmax_center_mm"],mic.coords[0])
            assert abs(2*mic.length-blade.metadata["Dmax_mm"])<.001
        print(i,round(solid.area,3),round(mic.length*2,4),[round(float(e.start_angle-e.end_angle),2) for e in pr])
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
        if i==5:root_area=s.area
        elif i==9:assert 1.5<=root_area/s.area<=2.0
        elif rotor:assert abs(s.area-target)<1e-10
        assert abs(solid.bounds[2]-solid.bounds[0]-p['bax']*1000)<.0002
        records.append({"Dmax мм":2*mic.length,"Затылочный угол °":s.back_angle,'Венец':inputs.iloc[i,0],'Высота %':(i%5)*25,'Z':int(inputs.iloc[i,1]),
            'Ширина мм':p['bax']*1000,'Хорда мм':chord,'Установка':g,
            'Вход по металлу':s.spec.inlet_metal_deg,'Выход по металлу':s.spec.outlet_metal_deg,
            'Выход потока':p['beta_out_actual_flow'],'Угол по горлу':s.angle,
            'Клин вход':w,'Клин выход':s.spec.trailing_wedge_deg,'Отношение касательных':s.ratio if i not in (5,9) else np.nan,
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
    inputs.to_csv(base/'inputs.csv',index=False)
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
    path=base/'ST_B_31_36_Vinogradov.dxf'
    doc.saveas(path)
    check=ezdxf.readfile(path)
    assert not check.audit().errors
    assert len(check.modelspace().query('ARC'))==54 and len(check.modelspace().query('SPLINE'))==10
    # Reuse only the plotting routine of the earlier sheet.
    plot=importlib.util.spec_from_file_location('plot_st',base.parent/'st_profiles_31_42'/'profile_st.py')
    plotter=importlib.util.module_from_spec(plot)
    plot.loader.exec_module(plotter)
    plotter.base=base
    # Match the circumferential direction of the KOMPAS sheet.
    shapes=[tuple(arr*[1,-1] for arr in shape) for shape in shapes]
    for cascade in [False,True]:plotter.sheet(df,shapes,cascade)

if __name__=='__main__':export()
