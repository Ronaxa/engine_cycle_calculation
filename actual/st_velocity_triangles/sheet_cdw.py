"""Native CDW, adapted from Turbinis-Curs 7b8d48e for the six ST sections."""
import os
import sys
import math
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import ezdxf
from kompas_view import (SheetView, assign, commit, draw_vectors, check_dims,
                         near, CENTERS, KEYS, INDICES, TITLES, unit, mm)


def sdk_session():
    root = Path(os.environ["ProgramFiles"])/"ASCON"
    directory = os.getenv("KOMPAS_BIN") or next(
        str(p.parent) for p in sorted(root.glob("KOMPAS*/Bin/ksapi.py"), reverse=True))
    sys.path.insert(0,directory)
    try:
        with os.add_dll_directory(directory):
            import ksapi
    finally:
        sys.path.pop(0)
    app = ksapi.GetKompas() or ksapi.GetKompasInvisible()
    if not app:
        import win32com.client
        host = win32com.client.Dispatch("KOMPAS.Application.5")
        app = ksapi.GetKompasInvisible() or ksapi.GetKompas()
        ksapi._host = host
    if not app:
        raise RuntimeError("Не удалось подключиться к КОМПАС v25")
    return ksapi, app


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
                          Angle2=e.dxf.end_angle,Direction=True,Style=1))
            checks.arcs+=1
    circles,_,gap=passage_geometry(contour,pitch)
    for c,r in circles:
        a.circle(paper(c),r*a.scale)
    a.circle(paper(row.get("display_circle_center_mm",row["thickness_center_mm"])),
             row.get("display_circle_diameter_mm",row["max_thickness_mm"])*a.scale/2)
    le,te=section_edges(section)
    start=np.array(le["center_mm"])-[le["radius_mm"],0]
    end=np.array(te["center_mm"])+[te["radius_mm"],0]
    front,rear=paper([start,end])
    inlet,tail=paper([start,end],pitch)
    left,right=sorted([front,inlet],key=lambda pt: pt[0])
    low,high=sorted([rear,tail],key=lambda pt: pt[0])
    ind=INDICES[col]
    a.line(front,rear,3)
    a.line(inlet,tail,3)
    normal=unit((rear-front)[::-1])*[-sign,sign]
    p,q=inlet,tail
    a.dim(p,q,(p+q)/2+normal*28,0,"b",ind)
    a.dim(low,high,(low+high)/2-[0,14],1,"t",ind)
    a.dim(right,high,[max(right[0],high[0])+26,y],2,"b","а."+ind)
    checks.lines.extend([row["chord_mm"],pitch,row["ba_mm"]])
    for edge,angle,side in [(le,110,-1),(te,245 if rotor else 295,-1 if rotor else 1)]:
        a.diameter(paper(edge["center_mm"],pitch if edge is te else 0),edge["radius_mm"]*a.scale,angle,side,16)
        checks.diameters.append(2*edge["radius_mm"])
    # Metal angles from the bisector of the two flank tangents at each edge.
    walls=[np.array(c["points_mm"]) for c in section["curves"] if "points_mm" in c]
    angles=[]
    for edge in (le,te):
        tangents=[]
        for wall in walls:
            for w in (wall,wall[::-1]):
                if abs(np.linalg.norm(w[0]-edge["center_mm"])-edge["radius_mm"])<1e-6:
                    tangents.append(unit(w[1]-w[0]))
        if len(tangents)!=2:
            raise ValueError("Нет двух касательных к кромке")
        u,v=sum(tangents)
        angles.append(math.degrees(math.atan2(abs(u),v)))
    beta1,beta2=angles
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
    a.text((x,y-79),"Горло "+mm(gap,3)+" мм",size=3.5)


def export_sheet(parameters,path):
    from sheet_1 import prepare_sheet
    point,sections,inlet,outlet,_=prepare_sheet(parameters)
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
    sdk,app=sdk_session()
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
            a.text((425,193),f"СТ    n = {point['rpm']:.0f} об/мин     πк = {point['pi_k']:g}     N = {mm(point['shaft_power_kw'])} кВт",size=5)
            b=SheetView(sdk,doc,0.25,"Треугольники скоростей")
            draw_vectors(b,checks)
            stamp=sheet.GetStamp()
            stamp.GetText(sdk.constants.ksStScale).SetStr("5:1")
            stamp.Update()
            if not d.SaveAs(str(staged)):
                raise RuntimeError("SaveAs CDW")
        finally:
            d.Close(sdk.constants.kdDoNotSaveChanges)
        verify(sdk,docs,staged,checks)
        staged.replace(target)
    finally:
        staged.unlink(missing_ok=True)
    return target


def verify(sdk,docs,path,checks):
    d=docs.Open(str(path),False,True)
    try:
        fmt=d.GetLayoutSheets().GetItem(0).GetFormat()
        if fmt.GetFormat()!=1 or fmt.IsVerticalOrientation():
            raise ValueError("A1")
        views=sdk.IKompasDocument2D(d).GetViewsAndLayersManager().GetViews()
        a,b=views.GetView(1),views.GetView(2)
        near([views.GetCount(),a.GetScale(),b.GetScale()],[3,5,.25])
        g=sdk.IDrawingContainer(a)
        curves=g.GetNurbses()
        near([curves.GetCount(),g.GetArcs().GetCount()],[len(checks.curves),checks.arcs])
        for j,xy in enumerate(checks.curves):
            obj=curves.GetNurbs(j)
            ok,pts,weights,knots=obj.GetNurbsParams([],[],[])
            if not ok or obj.IsClosed() or obj.GetDegree()!=len(xy):
                raise ValueError(j)
            near(np.reshape(pts,(-1,2)),xy)
        p=sdk.ISymbols2DContainer(a)
        v=sdk.ISymbols2DContainer(b)
        check_dims(sdk,p.GetLineDimensions(),checks.lines)
        check_dims(sdk,p.GetDiametralDimensions(),checks.diameters)
        check_dims(sdk,p.GetAngleDimensions(),checks.metal,"ααγ"*3+"ββγ"*3)
        check_dims(sdk,v.GetAngleDimensions(),checks.flow,"αβαβ"*3)
        near(v.GetLeaders().GetCount(),36)
    finally:
        d.Close(sdk.constants.kdDoNotSaveChanges)

