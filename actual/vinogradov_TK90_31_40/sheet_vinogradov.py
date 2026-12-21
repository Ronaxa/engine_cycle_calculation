"""Native CDW, adapted from Turbinis-Curs 7b8d48e for the six ST sections."""
import os
import sys
import math
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import ezdxf
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"st_velocity_triangles"))
from kompas_view import (SheetView, assign, commit, draw_vectors, check_dims,
                         near, CENTERS, KEYS, INDICES, TITLES, unit, mm)


import ctypes, json,io,contextlib
from shapely import maximum_inscribed_circle
from shapely.geometry import Polygon
from sheet_cdw import verify
from make_profiles import calculate

def prepare_sheet():
    env={}
    with contextlib.redirect_stdout(io.StringIO()):
        for i,cell in enumerate(json.load(open('../manual_TK90_trial.ipynb'))['cells'][:22]):
            if cell['cell_type']=='code':exec(''.join(cell['source']),env)
    st=env['st']
    data,shapes,contours=calculate()
    counts=data.groupby('Венец')['Z'].first()
    point=dict(stator_count=int(counts['СА']),rotor_count=int(counts['РК']),rpm=env['x'][8]*1000,pi_k=env['PI_K_SELECTED'],shaft_power_kw=env['TARGET_ST_OUTPUT_KW'])
    sections=[]
    for idx in [0,2,4,5,7,9]:
        row=data.iloc[idx]
        pts,le,te,gap=shapes[idx]
        curves=contours[idx]
        cir=maximum_inscribed_circle(Polygon(pts),tolerance=.0005)
        height=env['hs'] if idx<5 else env['h4']-env['RADIAL_CLEARANCE']
        info=dict(pitch_mm=row['Шаг выход мм'],ba_mm=row['Ширина мм'],gamma_deg=row['Установка'],chord_mm=row['Хорда мм'],gap=row['Горло мм'],area=row['Площадь мм²'],radius_mm=env['d']/2+1000*height*row['Высота %']/100)
        info.update(thickness_center_mm=cir.coords[0],max_thickness_mm=2*cir.length)
        sections.append(dict(row=info,edge_indices=(0,2),metal=(row["Вход по металлу"],row["Выход по металлу"]),curves=curves,sampled_contour=pts))
    flow=[]
    for m,h in enumerate([env['hs'],env['h4']]):
        rr=env['d']/2000+np.array([0,.5,1])*(h-env['RADIAL_CLEARANCE'])
        values={}
        for name,key in [('u','u'),('cu','cu'),('ca','ca')]:
            values[name[0]+str(m+1)+name[1:]]=np.interp(rr,st['r2' if m else 'r'],st[key+('2' if m else '')])
        flow.append(values)
    return point,sections,*flow,None
def summary(a,sections):
    cols=[48,38,38,38,38,38,38,38,38]
    xx=np.cumsum([48]+cols)
    for x in xx:a.line([x,10],[x,59])
    for yy in range(10,60,7):a.line([xx[0],yy],[xx[-1],yy])
    def put(j,values):
        for x,t in zip((xx[1:]+xx[:-1])/2,values):
            a.text((x,54-7*j),str(t),size=3.5)
    put(0,['Сечение','r, мм','b, мм','Ширина, мм','t, мм','b/t','Горло, мм','F, мм²','Угол уст.'])
    for j,s in enumerate(sections):
        r=s['row']
        put(j+1,[('СА ' if j<3 else 'РК ')+('корень','середина','периферия')[j%3],mm(r['radius_mm']),mm(r['chord_mm']),mm(r['ba_mm']),mm(r['pitch_mm']),mm(r['chord_mm']/r['pitch_mm'],3),mm(r['gap']),mm(r['area']),mm(r['gamma_deg'])+'°'])
    for j,line in enumerate(['Параметры силовой турбины','Диаметр втулки 124 мм. Материал РК — ЖС6К.',
                             'Радиальный зазор 0,4 мм. Осевой зазор 7 мм.',
                             'Шаг и радиусы сечений указаны на выходе из венца.',
                             'Профили 5:1. Масштаб скоростей 4 м/с в 1 мм.']):
        a.text((525,52-9*j),line,size=5 if not j else 4)
def pair(a,section,i,checks):
    from sheet_1 import section_edges, add_contour, passage_geometry
    rotor, col = divmod(i,3)
    sign = -1 if rotor else 1
    row = section["row"]
    pitch = row["pitch_mm"]
    contour = section["sampled_contour"]
    x,y = CENTERS[col], (485,295)[rotor]
    center = (contour[:,1].min()+contour[:,1].max()+pitch)/2

    def paper(xy,step=0):
        u,v = np.asarray(xy).T
        return np.stack((x+sign*a.scale*(v+step-center),y+a.scale*(row["ba_mm"]/2-u)),axis=-1)

    model = ezdxf.new().modelspace()
    for step in (0,pitch):
        add_contour(model,section,lambda pts:paper(pts,step),sign,"PROFILE")
        if "camber_mm" in section:
            a.poly(paper(section["camber_mm"],step),3)
    for e in model:
        if e.dxftype()=="SPLINE":
            xy=e.control_points[:,:2]
            a.spline(xy,e)
            checks.curves.append(xy/a.scale)
        else:
            arc=a.g.GetArcs().Add()
            a.coords(arc,c=np.array(e.dxf.center)[:2])
            commit(assign(arc,Radius=e.dxf.radius/a.scale,Angle1=e.dxf.start_angle,
                          Angle2=e.dxf.end_angle,Direction=False,Style=1))
            checks.arcs+=1
    circles,_,gap=passage_geometry(contour,pitch)
    for c,r in circles:
        a.circle(paper(c),r*a.scale)
    a.circle(paper(row.get("display_circle_center_mm",row["thickness_center_mm"])),
             row.get("display_circle_diameter_mm",row["max_thickness_mm"])*a.scale/2)
    le,te=section_edges(section)
    start=np.array(le["center_mm"])-[le["radius_mm"],0]
    end=np.array(te["center_mm"])+[te["radius_mm"],0]
    # Пересечение линии центров кромок с осевыми границами венца.
    slope=-1/math.tan(math.radians(row["gamma_deg"]))
    start[1]-=le["radius_mm"]*slope
    end[1]+=te["radius_mm"]*slope
    front,rear=paper([start,end])
    inlet,tail=paper([start,end],pitch)
    left,right=sorted([front,inlet],key=lambda pt: pt[0])
    low,high=sorted([rear,tail],key=lambda pt: pt[0])
    ind=INDICES[col]
    a.line(front,rear,3)
    a.line(inlet,tail,3)
    normal=unit((rear-front)[::-1])*[-sign,sign]
    p,q=inlet,tail
    a.dim(p,q,(p+q)/2+normal*(39 if rotor else (44,48,50)[col]),0,"b",ind)
    a.dim(low,high,(low+high)/2-[0,14],1,"t",ind)
    a.dim(right,high,[max(right[0],high[0])+(36 if rotor else (42,45,46)[col]),y],2,"b","а."+ind)
    checks.lines.extend([row["chord_mm"],pitch,row["ba_mm"]])
    for edge,angle,side in [(le,110,-1),(te,270,-1 if rotor else 1)]:
        a.diameter(paper(edge["center_mm"],pitch if edge is te else 0),edge["radius_mm"]*a.scale,angle,side,(28 if col!=2 or not rotor else 31) if edge is te else 16)
        checks.diameters.append(2*edge["radius_mm"])
    beta1,beta2=section['metal']
    gamma=row["gamma_deg"]
    checks.metal.extend([beta1,beta2,gamma])
    if rotor:
        a.angle(inlet,0,beta1,18,inlet+[-15,28],-1,"β","1л."+ind)
        a.angle(rear,-beta2,0,14,rear+[36,10],1,"β","2л."+ind)
        a.angle(rear,-gamma,0,23,rear+[36,-15],1,"γ",ind)
    else:
        a.angle(inlet,180-beta1,180,16,inlet+[10,28],1,"α","0л."+ind)
        a.angle(rear,180,180+beta2,15,rear+[-23,9],-1,"α","1л."+ind)
        a.angle(rear,180,180+gamma,25,rear+[-25,-14],-1,"γ",ind)
    a.text((x,y+76),TITLES[col]+"    r="+mm(row["radius_mm"])+" мм",size=4)
    a.text((x if rotor else x-35,y-81),f"a = {mm(gap,2)} мм     b/t = {mm(row['chord_mm']/pitch,3)}     F = {mm(row['area'])} мм²",size=4)


def export_sheet(sdk,app,path):
    point,sections,inlet,outlet,_=prepare_sheet()
    target=Path(path).resolve()
    target.parent.mkdir(parents=True,exist_ok=True)
    staged=target.with_name(uuid4().hex+".cdw")
    checks=SimpleNamespace(curves=[],arcs=0,lines=[],diameters=[],metal=[],velocity={},flow=[])
    for j,key in enumerate(KEYS):
        for k,station,data in [(1,"inlet",inlet),(2,"outlet",outlet)]:
            c=np.array([-data[f"c{k}u"][j],-data[f"c{k}a"][j]])
            w=c+[data[f"u{k}"][j],0]
            checks.velocity[key,station,"C"]=c
            checks.velocity[key,station,"W"]=w
            for v in (c,w):
                checks.flow.append(math.degrees(math.atan2(-v[1],abs(v[0]))))
    setter=sdk.ksapi.INurbs_SetNurbsParams
    setter.argtypes=[*setter.argtypes[:-1],ctypes.c_int32]
    docs=app.GetDocuments()
    if docs.GetItemByFilePath(str(target)):
        raise RuntimeError("Закройте открытый выходной чертёж")
    d=docs.Add(sdk.constants.ksDocumentDrawing,False)
    try:
        try:
            doc=sdk.IKompasDocument2D(d)
            assign(sdk.IDocument2DSettings(doc.GetDocumentSettings()),
                   AngleDimensionTextFormat=sdk.constants.ksDimTextFormatGDD,
                   Accuracy=2,ShowTerminalZeros=False,DecimalDelimiterType=0)
            sheet=d.GetLayoutSheets().GetItem(0)
            assign(sheet.GetFormat(),Format=1,VerticalOrientation=False)
            commit(sheet)
            a=SheetView(sdk,doc,5.0,"Профили СТ")
            for i,s in enumerate(sections):
                pair(a,s,i,checks)
            for y,name,key in [(577,"Сопловой аппарат","stator_count"),(388,"Рабочее колесо","rotor_count")]:
                a.text((425,y),f"{name}   Z = {point[key]}",size=8)
            a.text((425,193),f"СТ    n = {point['rpm']:.0f} об/мин     πк = {point['pi_k']:g}     N = {mm(point['shaft_power_kw'],3)} кВт",size=5)
            b=SheetView(sdk,doc,0.25,"Треугольники скоростей")
            draw_vectors(b,checks)
            summary(a,sections)
            stamp=sheet.GetStamp()
            stamp.GetText(sdk.constants.ksStScale).SetStr("5:1")
            for cell,txt in {1:'Профилирование\nсиловой турбины',2:'Курсовой проект',9:'МГТУ им. Н. Э. Баумана\nГруппа Э3-91',110:'Маклаков С.О.',111:'Новицкий Б.Б.'}.items():
                stamp.GetText(cell).SetStr(txt)
            stamp.Update()
            if not d.SaveAs(str(staged)):
                raise RuntimeError("SaveAs CDW")
        finally:
            d.Close(sdk.constants.kdDoNotSaveChanges)
        verify(sdk,docs,staged,checks)
        staged.replace(target)
        print("verified",target,flush=True)
    finally:
        staged.unlink(missing_ok=True)
    return target



if __name__=="__main__":
    from modules.kompas.runtime import load_sdk,kompas_session
    sdk,bin_dir=load_sdk()
    with kompas_session(sdk,bin_dir) as app:
        output = export_sheet(sdk,app,Path("ST_Vinogradov_31_40.cdw"))
        converter=app.GetConverterByPath(str(bin_dir/"libPdf2d.so"))
        if not converter.Convert(str(output),str(output.with_suffix(".pdf")),0,False):
            raise RuntimeError("PDF export failed")
