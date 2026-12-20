"""Лист А1 СТ через генератор Turbinis-Curs, ревизия 384fc9a."""
from pathlib import Path
from tempfile import TemporaryDirectory
import contextlib, io, json
import numpy as np
import pandas as pd
import sys,os,importlib.util
base=Path(__file__).resolve().parent
from model import build_section, spec, inputs
notebook=Path(os.environ.get("ST_NOTEBOOK",base.parent/'manual_final.ipynb'))
from modules.kompas import h16, blades
from modules.geometry.vinogradov import analytic_walls
from modules.geometry.profiles import channel_geometry, _book_max_inscribed_circle

def flow():
    env={}
    with contextlib.redirect_stdout(io.StringIO()):
        for c in json.loads(notebook.read_text())['cells'][:22]:
            if c['cell_type']=='code':
                exec(''.join(c['source']),env)
    return dict(env['st'],rpm=env['x'][8]*1000)

def profile(i):
    p=spec(i).copy()
    s=build_section(i)
    points=s.blade.contour(1601)
    expected=pd.read_csv(base/'sections.csv')
    key=('SA_' if i<5 else 'RK_')+str(25*(i%5))
    np.testing.assert_allclose(points*1000,expected.loc[expected.section==key,['x_mm','y_mm']],atol=1e-7,rtol=0)
    contacts=s.contacts
    gap=s.blade.metadata['throat_m']
    tol=p['bax']/160**2
    su,pr=analytic_walls(s,tol)
    poly=np.vstack((su,pr[-2::-1]))
    center,radius=_book_max_inscribed_circle(poly,tol)
    z=int(inputs.iloc[i,1])
    p.update(kind=inputs.iloc[i,0],beta_out_flow=p['beta_out_actual_flow'],Z=z,radius=p['pitch']*z/(2*np.pi),beta_in_flow=inputs.iloc[i,5],
        beta_out_metal=s.spec.outlet_metal_deg,vinogradov_section=s,
        suction=su,pressure=pr,polygon=poly,discretization_error_m=tol,
        thickness_circle_center=center,maximum_thickness_m=2*radius,
        throat_vinogradov_m=gap,throat_book_contacts=contacts,
        chord=s.blade.metadata['chord_m'],te=2*p['rTE'],gamma_back_deg=s.back_angle)
    p.update(channel_geometry(p,p['pitch'],p['height_in'],p['height_out']))
    if not p['geometry_valid'] or p['minimum_clearance_m']+2*tol<p['throat_m']:
        raise ValueError(f'Проверить канал {i}')
    print(i, 'gap',gap*1000,'channel angle',p['throat_angle_deg'],flush=True)
    np.testing.assert_allclose(p['throat_angle_deg'],s.angle,atol=1e-8)
    su,pr=analytic_walls(s,tol/256)
    p["polygon"]=np.vstack((su,pr[-2::-1]))
    if i==9:
        from modules.dxf.unit import unit_thickness_circle
        center,r=unit_thickness_circle(p)
        np.testing.assert_allclose(2*r,p['maximum_thickness_m']*1000,atol=.002)
    return p

class SheetSource(h16.H16Source):
    def group(self,kind,layer,count,index,total=6):
        if layer==blades.TANGENTS and kind=="LINE":
            # Both root profiles have two tangents per pressure arc.
            assert total==2
            lines=self.sp.query('LINE[layer=="VINOGRADOV_TANGENTS"]')
            assert len(lines)==2*count+80
            return lines[:count+44] if index==0 else lines[count+44:]
        return super().group(kind,layer,count,index,total)

def source(st):
    ps={(name,j):profile(5*k+j) for k,name in enumerate(blades.ROWS) for j in (0,2,4)}
    rr,gas={},{}
    for j in (0,2,4):
        sa,rk=[ps[name,j] for name in blades.ROWS]
        r=inputs.iloc[j+5,3]*rk['Z']/(2000*np.pi)
        r2=rk['radius']
        def at(key):return np.interp(r,st['r'],st[key])
        def out(key):return np.interp(r2,st['r2'],st[key])
        omega=st['rpm']*np.pi/30
        beta1=np.degrees(np.arctan2(at('ca'),at('cu')-omega*r))
        beta2=np.degrees(np.arctan2(out('ca2'),omega*r2-out('cu2')))
        rr[j]=dict(in_r=r,out_r=r2,in_c=np.hypot(at('cu'),at('ca')),
                   in_alpha=np.degrees(np.arctan2(at('ca'),at('cu'))),in_beta=beta1,out_beta=beta2,
                   out_ca=out('ca2'),out_cu=out('cu2'))
        gas[j]=dict(in_r=sa['radius'],rho=np.interp(sa['radius'],st['r'],st['rho']))
    radial=dict(blade_sections=pd.DataFrame.from_dict(rr,orient='index').reindex(range(5)),
                sections=pd.DataFrame.from_dict(gas,orient='index').reindex(range(5)))
    return SheetSource(dict(profiles=ps,state=dict(n=st['rpm']),radials={1:radial}))

def export(st):
    src=source(st)
    if src.counts!={'СА2':31,'РК2':36}: raise ValueError('Ожидается вариант А 31/36')
    # Генератор наносит α1 по входным векторам РК, а не на границе зазора.
    for row,key in zip(src.rows,blades.KEYS):
        row['α₁, °'],row['β₁, °']=src.vector_angles(key,'inlet')
        row['β₂, °']=src.vector_angles(key,'outlet')[1]
    sdk,bin_dir=h16.load_sdk()
    target=base/'Sheet1_SA4_RK_A_36.cdw'
    with TemporaryDirectory(dir=base) as tmp:
        path=Path(tmp)/target.name
        with h16.kompas_session(sdk,bin_dir) as app:
            if app.GetDocuments().GetItemByFilePath(str(target)) is not None:
                raise RuntimeError(f'Лист уже открыт {target}')
            from unittest.mock import patch
            with patch.object(blades,"rotor_chord_nominal",lambda x:None):
                blades.create(app,path,src,sdk)
            blades.place_labels(app,path,sdk)
            # КОМПАС округляет 11,25 до 11,3 при промежуточной точности 0,1.
            from unittest.mock import patch
            mm=blades.mm
            def label(x,n=2):
                return mm(x+1e-8,n) if n==1 else mm(x,n)
            with patch.object(blades,"mm",label),patch.object(blades,"rotor_chord_nominal",lambda x:None):
                blades.verify(app,path,src,sdk)
            h16.finish_sheet(app,path,src,sdk)
            doc=app.GetDocuments().Open(str(path),False,False)
            try:
                drawing=sdk.IKompasDocument2D(doc)
                vectors=drawing.GetViewsAndLayersManager().GetViews().GetView(2)
                scale=vectors.GetScale()
                assert scale==0.25
                leaders=sdk.ISymbols2DContainer(vectors).GetLeaders()
                for col,cx in enumerate(blades.CENTERS):
                    for idx,dx in [(5,(-122,-91,-91)[col]),(3,(-54,-30,-12)[col])]:
                        leader=leaders.GetLeader(col*12+idx)
                        sdk.IBranchs(leader).SetX0(float(cx+20+dx)/scale)
                        blades.commit(leader)
                view=drawing.GetViewsAndLayersManager().GetViews().GetView(1)
                view.SetCurrent(True)
                from types import SimpleNamespace
                sys.path.insert(0,str(base.parent/'st_velocity_triangles'))
                from kompas_view import SheetView
                a=SheetView.__new__(SheetView)
                a.sdk=sdk
                a.scale=5.
                a.g=sdk.IDrawingContainer(view)
                a.text((325,35),'СТ. СА 31, РК 36. Частота вращения 60 605 об/мин. Диаметр втулки 105 мм.',size=4.5)
                a.text((325,21),'Радиальный зазор 0,3 мм. Сечения РК построены на 0, 50 и 100 % высоты пера.',size=4.5)
                stamp=doc.GetLayoutSheets().GetItem(0).GetStamp()
                for cell,txt in {1:'Профилирование\nсиловой турбины',2:'Курсовой проект',9:'МГТУ им. Н. Э. Баумана\nГруппа Э3-91',110:'Маклаков С.О.',111:'Новицкий Б.Б.'}.items():
                    stamp.GetText(cell).SetStr(txt)
                stamp.Update()
                if not doc.Save():raise RuntimeError('Штамп не сохранён')
            finally:
                doc.Close(sdk.constants.kdDoNotSaveChanges)
            if not blades.preview(app,bin_dir,path):raise RuntimeError('Нет PDF-конвертера или pdftoppm')
        for ext in ('.pdf','.png','.cdw'):
            path.with_suffix(ext).replace(target.with_suffix(ext))
    print(target)

if __name__=='__main__':
    export(flow())
