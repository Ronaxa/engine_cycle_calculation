"""Обновление торцевого вида на копии вручную отредактированного листа 2."""
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import numpy as np
from shapely import box,Point
from generate import b,root,here
from modules.kompas.blisk_model import Arc,clipped_paths

def redraw(sdk,d,data):
    circles,arcs,curves=data
    vs=b.views(sdk,d)
    v=vs.GetView(2)
    assert v.GetName()=='Вид спереди'
    a=b.View.__new__(b.View)
    a.sdk=sdk
    a.v=v
    a.scale=v.GetScale()
    a.g=sdk.IDrawingContainer(v)
    a.sy=sdk.ISymbols2DContainer(v)
    v.SetCurrent(True)
    scale=a.scale
    assert scale==2.5
    g=a.g
    groups=[(g.GetPolyLines2D(),'GetPolyLine2D',18),(g.GetArcs(),'GetArc',15)]
    for items,getter,count in groups:
        assert items.GetCount()==count
        for i in reversed(range(count)):
            if not getattr(items,getter)(i).Delete():raise RuntimeError('Не удалось удалить контур')
    for x,y,r,style in circles:
        if style==1:
            assert np.hypot(x,y)<.001
            a.arc((0,0),r*scale,90.,180.)
    lines=[xy for xy,s in curves if s==1]
    for o,style in arcs:
        if style!=1:continue
        angle=(o.end-o.start)%360
        t=np.deg2rad(o.start+np.linspace(0,angle,max(3,int(np.ceil(angle*np.sqrt(o.radius)/4))+1)))
        lines.append(o.center+o.radius*np.c_[np.cos(t),np.sin(t)])
    for p in clipped_paths(lines,box(-80,0,0,80)):
        a.path(p*scale)
    title=g.GetDrawingTexts().GetDrawingText(0)
    if not title.Delete():raise RuntimeError('Заголовок')
    from shapely import LineString,get_parts
    ray=LineString([[0,0],80*b.vec(125)])
    pt=max((q for line in lines for q in get_parts(LineString(line).intersection(ray))),key=lambda p:p.distance(Point(0,0)) if not p.is_empty else -1)
    if not a.sy.GetLeaders().GetLeader(0).Delete():raise RuntimeError('Выноска')
    a.callout(np.array(pt.coords[0])*scale,(-150,211),'Число лопаток 36',-1)
    a.title(-101,262,'Вид спереди',8.)
    a.v=vs.GetView(6)
    a.v.SetCurrent(True)
    a.g=sdk.IDrawingContainer(a.v)
    a.scale=1.
    notes=a.g.GetDrawingTexts()
    for i in range(notes.GetCount()):
        obj=notes.GetDrawingText(i)
        txt=sdk.IText(obj).GetStr()
        if 'Вид спереди показан условно' in txt:
            rows=txt.replace('Вид спереди показан условно','Вид спереди построен по модели блиска').replace('Контур диска взят из продольного разреза','Ступица уточнена по модели блиска').splitlines()
            if not obj.Delete():raise RuntimeError('Примечания')
            a.requirements(rows)
            break
    vs.GetView(0).SetCurrent(True)

def project(mesh):
    import shapely as sh

    assert len(mesh)%36==0
    count=len(mesh)//36
    blades=[]
    for i in range(36):
        body=mesh[i*count:(i+1)*count]
        # Ось X направлена к наблюдателю. Правая ось чертежа соответствует -Z.
        faces=[(p,f) for p,f in body if np.max(np.hypot(*p[:,1:].T))>60]
        tri=np.vstack([p[f] for p,f in faces])
        xy=tri[:,:,[2,1]]*[-1,1]
        q=sh.union_all(sh.polygons(xy),grid_size=.0001)
        shape=sh.Polygon(max(sh.get_parts(q),key=lambda p:p.area).exterior)
        assert 200<shape.area<230
        blades.append(shape.simplify(.004))
    blades.sort(key=lambda q:np.arctan2(q.centroid.y,q.centroid.x))
    lines=[]
    for i,blade in enumerate(blades):
        # На стыке видна выходная кромка предыдущей по часовой стрелке лопатки.
        nearer=blades[(i+1)%36]
        assert blade.intersection(nearer).area>1.
        rem=blade.exterior.difference(nearer)
        lines.extend((np.array(p.coords),1) for p in sh.get_parts(sh.line_merge(rem)) if p.length>.01)
    rings=[14.5,18.,18.5,26.2604,41.6948,42.0448,43.4333,43.7833,49.5,50.,52.5]
    radii=np.hypot(*np.vstack([p[:,1:] for p,f in mesh[:count]]).T)
    for r in rings:assert np.min(abs(radii-r))<.001
    return [(0,0,r,1) for r in rings],[],lines

def hub(sdk,d):
    vs=b.views(sdk,d)
    for i,y in [(1,16.),(3,-6.5)]:
        v=vs.GetView(i)
        v.SetCurrent(True)
        g=sdk.IDrawingContainer(v)
        def shifted(xy):
            a=np.reshape(xy,(-1,2)).copy()
            mask=np.isclose(a[:,1],y,atol=.0001)
            assert mask.sum()>=2
            a[mask,1]=y-1.5
            return a.ravel().tolist()
        area,=b.hatch_polygons(sdk,g)
        points=shifted(np.array(area.exterior.coords)[:-1])
        o=g.GetPolyLines2D().GetPolyLine2D(0)
        o.SetPoints(shifted(o.GetPoints()))
        b.commit(o)
        hatch=g.GetHatches().GetHatch(0)
        outline=g.GetPolyLines2D().Add()
        outline.SetPoints(points)
        b.commit(b.assign(outline,Closed=True,Style=2))
        bounds=sdk.IBoundariesObject(hatch)
        bounds.Clear()
        if not bounds.AddBoundaries([outline],True):raise RuntimeError('Граница штриховки')
        b.commit(hatch)
        sy=sdk.ISymbols2DContainer(v)
        if i==1:
            dim=sy.GetBreakLineDimensions().GetBreakLineDimension(5)
            b.assign(dim,Y1=14.5,Y2=14.5)
            sdk.IDimensionText(dim).SetNominalValue(29.)
            b.commit(dim)
        dims=sy.GetLineDimensions()
        for j in range(dims.GetCount()):
            dim=dims.GetLineDimension(j)
            for k in ('1','2'):
                if abs(getattr(dim,'GetY'+k)()-y)<.001:
                    getattr(dim,'SetY'+k)(y-1.5)
                    b.commit(dim)

def update(sdk,app,bin_dir,source,out,data):
    shutil.copyfile(source,out)
    d=app.GetDocuments().Open(str(out),False,False)
    try:
        hub(sdk,d)
        redraw(sdk,d,data)
        if not d.Save():raise RuntimeError('Ошибка записи')
    finally:d.Close(sdk.constants.kdDoNotSaveChanges)
    if not b.preview(app,bin_dir,out):raise RuntimeError('Нет PDF')
    with b.document(sdk,app,out) as saved:
        vs=b.views(sdk,saved)
        assert vs.GetCount()==7
        for i,y in [(1,14.5),(3,-8.)]:
            poly,=b.hatch_polygons(sdk,sdk.IDrawingContainer(vs.GetView(i)))
            assert poly.is_valid and abs(poly.bounds[1]-y)<.001
        assert sdk.IDrawingContainer(vs.GetView(2)).GetArcs().GetCount()==11
        assert sdk.IDrawingContainer(vs.GetView(5)).GetNurbses().GetCount()==9
        assert sdk.ISymbols2DContainer(vs.GetView(6)).GetDrawingTables().GetCount()==2
        dims=sdk.ISymbols2DContainer(vs.GetView(1)).GetBreakLineDimensions()
        assert sdk.IDimensionText(dims.GetBreakLineDimension(5)).GetNominalText().GetStr()=='29'

def main():
    source=root/'A1_lists/Лист2.cdw'
    target=source.with_name('Лист2 (по модели).cdw')
    sdk,bin_dir=b.load_sdk()
    with TemporaryDirectory(dir=here) as folder,b.kompas_session(sdk,bin_dir) as app:
        model=Path(folder)/'blisk.m3d'
        shutil.copyfile(root/'A1_lists/Лопатка СТ.m3d',model)
        with b.document(sdk,app,model) as d:
            part=sdk.IKompasDocument3D(d).GetTopPart()
            feature=sdk.IFeature(part)
            assert len(feature.GetResultBodies())==36
            mesh=[]
            for obj in feature.GetModelObjects([6]):
                ok,p,idx,_=sdk.IFace(obj).GetTessellation().GetFacetPoints([],[],[])
                if not ok:raise RuntimeError('Не выгружена грань')
                mesh.append((np.reshape(p,(-1,3)),np.reshape(idx,(-1,3))))
        out=Path(folder)/target.name
        update(sdk,app,bin_dir,source,out,project(mesh))
        for ext in ('.pdf','.png','.cdw'):
            dest=target.with_suffix(ext)
            if dest.exists():raise FileExistsError(dest)
        for ext in ('.pdf','.png','.cdw'):
            out.with_suffix(ext).replace(target.with_suffix(ext))

if __name__=='__main__':
    main()
