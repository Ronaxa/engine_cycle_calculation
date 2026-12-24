"""Лист А1 блиска СТ. Запуск из engine_cycle через .venv-sheet1/bin/python."""
import sys, shutil, ctypes
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np
import ezdxf
from shapely import Point, LineString
from shapely.affinity import translate
here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path.insert(0,str(here.parent/'ST_SA4_RK_A'))
from sheet1 import profile
from modules.dxf.unit import split_profile, profile_mean_line, unit_thickness_circle
from modules.kompas import blisk as b
from modules.kompas.blisk_model import Wall, Profile, Section, segments

def profiles():
    ps,cs=[],[]
    for i in [9,7,5]:
        p=profile(i)
        assert p['Z']==36
        center,_=unit_thickness_circle(p)
        walls,split,dirs=split_profile(p)
        _,cam=profile_mean_line(p,split,dirs)
        def wall(k):
            a=walls[k]
            return Wall(a['controls']-center,a['weights'],a['knots']/a['knots'][-1])
        q=Profile(round(p['radius']*1000,5),wall('suction'),wall('pressure'))
        np.testing.assert_allclose(q.suction.edge_radii(),1000*np.array([p['rLE'],p['rTE']]),atol=1e-6)
        cs.append(ezdxf.new().modelspace().add_open_spline(cam.c-center,degree=3,knots=cam.t,dxfattribs={'layer':'CAMBER'}))
        ps.append(q)
    np.testing.assert_allclose([p.radius for p in ps],[72.5,62.5,52.5])
    return ps,cs

def read_disk(sdk,app,copy):
    with b.document(sdk,app,copy) as d:
        g=sdk.IDrawingContainer(b.views(sdk,d).GetView(1))
        disks=[q for q in b.hatch_polygons(sdk,g) if 500<q.area<600 and 96<q.bounds[0]<98]
        disk,=disks
        ls=g.GetLineSegments()
        lines=[]
        for i in range(ls.GetCount()):
            l=ls.GetLineSegment(i)
            lines.append((l.GetX1(),l.GetY1(),l.GetX2(),l.GetY2(),l.GetStyle()))
    axis=np.median([y for x,y,u,v,s in lines if s==3 and abs(u-x)>140 and abs(y-v)<1e-5])
    y=disk.bounds[3]
    assert abs(y-axis-52.5)<.001 and disk.is_valid
    ends=sorted([(x,u,v) for x,t,u,v,s in lines if s==1 and abs(t-y)<.001 and 98<x<117 and 62<v<66]+
                [(u,x,t) for x,t,u,v,s in lines if s==1 and abs(v-y)<.001 and 98<u<117 and 62<t<66])
    l,r=ends
    cx=(l[0]+r[0])/2
    disk=translate(disk,-cx,-axis)
    blade=np.array([[l[0],y],[l[1],l[2]],[r[1],r[2]],[r[0],y]])-[cx,axis]
    print('Перо, мм',blade)
    np.testing.assert_allclose(blade[:,0],[-7.77,-4.8,4.60444,7.77],atol=.001)
    np.testing.assert_allclose(disk.bounds,[-10.4952,16,17.4952,52.5],atol=.001)
    return disk,blade

def section(a,w,center=None,radius=None):
    if center is None:
        center=np.zeros(2)
        areas=[w.disk]
        paths=[np.array(w.disk.exterior.coords),w.blade]
    else:
        window=Point(center).buffer(radius,quad_segs=128)
        areas=[w.disk.intersection(window)]
        paths=[xy for line in (w.disk.exterior,LineString(w.blade)) for xy in segments(line.intersection(window))]
        a.circle((0,0),radius*a.scale)
    a.section(Section(paths,[],areas),center)

def axial(a,w,windows):
    section(a,w)
    a.line((-120,0),(110,0),3)
    for i,(name,p) in enumerate(zip(b.SECTIONS,w.profiles)):
        y=p.radius*a.scale
        a.line((-55,y),(53,y))
        for sign in (-1,1):
            x=sign*47
            a.line((x-6,y),(x+6,y),1)
            a.leader((x,y+11),(x,y),sign)
            a.title(x+sign*6,y+7,name,6.)
        a.diameter_at_axis((-55,y),-108+14*i,42-i*7)
    for i,(x,r) in enumerate([(-10.495,19),(-8.495,17),(10.495,16)]):
        a.diameter_at_axis((x*2.5,r*2.5),-38-i*13,8+i*6)
    for (center,radius),letter,angle in zip(windows,'АБ',[-38,6]):
        a.circle(center*2.5,radius*2.5)
        pt=2.5*(center+radius*b.vec(angle))
        a.callout(pt,pt+31*b.vec(angle),letter)
    a.dim((-10.4952*2.5,50),(17.4952*2.5,40),(0,-22),1,'','',accuracy=2)
    a.title(0,262,'Осевое сечение',8.)

def details(doc,sdk,w,windows):
    for i,((center,radius),name,x,y) in enumerate(zip(windows,['А. Ступица','Б. Обод'],[151.,574.],[408.,119.])):
        a=b.View(sdk,doc,5.,name,x,y)
        section(a,w,center,radius)
        a.title(0,119 if not i else 85,'А (5:1)' if not i else 'Б (5:1)',8.)
        def pt(x,y):return (np.array([x,y])-center)*5.
        def dim(l,r,h):a.dim(pt(*l),pt(*r),((pt(*l)[0]+pt(*r)[0])/2,h),1,'','',accuracy=2)
        if not i:
            dim((-10.4952,19),(10.4952,16),-101)
            dim((10.4952,16),(17.4952,16),-101)
            dim((-5.658,33.307),(5.658,33.307),100)
            a.callout(pt(-9.495,18),(-78,-62),'2×45°',-1)
            a.callout(pt(17.245,18.25),(82,-51),'0,5×45°')
        else:
            dim((-10.4952,50),(10.4952,50),-88)
            dim((-7.77,52.5),(7.77,52.5),66)
            a.callout(pt(-10.349,49.646),(-65,23),'R0,5',-1)
            a.callout(pt(-4.926,48.621),(-64,-30),'R3',-1)

def front(a,w):
    s=a.scale
    for r in (16,17,19,26.26,49.5,52.5):
        a.arc((0,0),r*s,90.,180.)
    # Схема деления венца. Угол между соседними лопатками точный.
    for j in range(w.blades//4):
        t=90+j*360/w.blades
        a.arc((0,0),72.5*s,t+.6,t+9.4)
        for k in (-1,1):
            rr=np.linspace(52.5,72.5,41)
            ang=np.deg2rad(t+5+k*(4.85-.45*((rr-52.5)/20)**2))
            a.path(s*rr[:,None]*np.column_stack((np.cos(ang),np.sin(ang))))
    a.line((-196,0),(12,0),3)
    a.line((0,-13),(0,195),3)
    a.radial(52.5,90.,180.,165.,31.)
    a.callout(72.5*s*b.vec(125),(-150,211),'Число лопаток 36',-1)
    a.title(-101,262,'Вид спереди (схема)',8.)

class ProfileView(b.View):
    # Длинная периферийная кромка требует большего поля развёртки.
    def poly(self,xy,style):
        if style==2 and np.mean(xy[:,1]) < -100:
            xy=xy-[0,19]
        super().poly(xy,style)

    def line(self,a,end,style=2):
        if a[1]==-108:
            a=(a[0],-127)
        if a[1]==-116:
            a=(a[0],-135)
        super().line(a,end,style)

def tables(w):
    rows,coords=b.table_data(w)
    for row,p in zip(rows[1:],w.profiles):
        row[2:]=[b.mm(r,3) for r in p.suction.edge_radii()]
    return rows,coords

def create(sdk,app,path,w,cs):
    with b.document(sdk,app) as d:
        doc=sdk.IDrawingDocument(d)
        b.assign(sdk.IDocument2DSettings(doc.GetDocumentSettings()),Accuracy=2,ShowTerminalZeros=False,DecimalDelimiterType=0)
        sheet=d.GetLayoutSheets().GetItem(0)
        b.assign(sheet.GetFormat(),Format=1,VerticalOrientation=False)
        b.commit(sheet)
        windows=[(np.array([3.5,22.5]),16.5),(np.array([0.,50.]),13.)]
        axial(b.View(sdk,doc,2.5,'Осевое сечение',390.,265.),w,windows)
        front(b.View(sdk,doc,2.5,'Вид спереди',762.,265.),w)
        details(doc,sdk,w,windows)
        setter=sdk.ksapi.INurbs_SetNurbsParams
        types=setter.argtypes
        setter.argtypes=[*types[:-1],ctypes.c_int32]
        try:
            a=ProfileView(sdk,doc,10.,'Сечения пера',118.,158.)
            b.draw_profiles(a,w,cs)
        finally:setter.argtypes=types
        a=b.View(sdk,doc,1.,'Таблицы и примечания',0.,0.)
        edges,coords=tables(w)
        a.title(370,203,'Радиусы сечений и кромок, мм',6.)
        a.table(300.,193.,edges,35.,10.)
        a.title(362,139,'Координаты точек профиля, мм',6.)
        merges=[(0,0,2,0)]
        for j in (1,5,9):
            merges.extend([(0,j,0,j+3),(1,j,1,j+1),(1,j+2,1,j+3)])
        a.table(242.,132.,coords,18.5,8.,merges)
        a.requirements(['1.   Эскиз для согласования.','2.   36 лопаток с угловым шагом 10°.',
            '3.   Радиусы сечений даны на выходе из РК.','4.   Начало координат — центр наибольшей',
            '      вписанной окружности сечения.','5.   Точки отсчитаны от входной кромки.',
            '6.   Контур диска взят из продольного разреза.','7.   Вид спереди показан условно.',
            '8.   Уточнить ширину пера на периферии','      по разрезу 9,40 мм, по листу 1 — 9,60 мм.',
            '9.   Шлицы и посадки уточнить.'])
        stamp=sheet.GetStamp()
        for key,text in {1:'Блиск силовой турбины\nЭскиз',2:'Курсовой проект',6:'2,5:1',9:'МГТУ им. Н. Э. Баумана\nГруппа Э3-91',110:'Маклаков С.О.'}.items():
            stamp.GetText(key).SetStr(text)
        stamp.Update()
        if not d.SaveAs(str(path)):raise RuntimeError('Не сохранён CDW')

def verify(sdk,app,path,w,cs):
    with b.document(sdk,app,path) as saved:
        fmt=saved.GetLayoutSheets().GetItem(0).GetFormat()
        assert fmt.GetFormat()==1 and not fmt.IsVerticalOrientation()
        vs=b.views(sdk,saved)
        assert vs.GetCount()==7
        b.near([vs.GetView(i).GetScale() for i in range(1,7)],[2.5,2.5,5,5,10,1])
        for i in (1,3,4):
            q,=b.hatch_polygons(sdk,sdk.IDrawingContainer(vs.GetView(i)))
            assert q.is_valid
            if i==1:assert q.symmetric_difference(w.disk).area<.01
        curves=sdk.IDrawingContainer(vs.GetView(5)).GetNurbses()
        assert curves.GetCount()==9
        for i,p in enumerate(w.profiles):
            for j,wall in enumerate((p.suction,p.pressure,cs[i])):
                ok,points,weights,knots=curves.GetNurbs(3*i+j).GetNurbsParams([],[],[])
                assert ok
                b.near(points,wall.points.ravel() if j<2 else wall.control_points[:,:2].ravel())
                b.near(weights,wall.weights if j<2 else np.ones(len(points)//2))
                b.near(knots,wall.knots if j<2 else b.normalized_knots(wall))
        grids=sdk.ISymbols2DContainer(vs.GetView(6)).GetDrawingTables()
        assert grids.GetCount()==2
        for k,rows in enumerate(tables(w)):
            grid=sdk.ITable(grids.GetDrawingTable(k))
            for i,row in enumerate(rows):
                for j,v in enumerate(row):
                    if v:assert sdk.IText(grid.GetCell(i,j).GetText()).GetStr().strip()==v

def main():
    ps,cs=profiles()
    sdk,bin_dir=b.load_sdk()
    target=here/'Блиск СТ (эскиз).cdw'
    with TemporaryDirectory(dir=here) as tmp,b.kompas_session(sdk,bin_dir) as app:
        if app.GetDocuments().GetItemByFilePath(str(target)) is not None:
            raise RuntimeError('Закройте предыдущий эскиз перед обновлением')
        copy=Path(tmp)/'long.cdw'
        shutil.copyfile(root/'A1_lists/лист3.cdw',copy)
        disk,blade=read_disk(sdk,app,copy)
        w=SimpleNamespace(profiles=ps,blades=36,disk=disk,blade=blade)
        path=Path(tmp)/target.name
        create(sdk,app,path,w,cs)
        print('CDW создан')
        verify(sdk,app,path,w,cs)
        print('CDW проверен')
        if not b.preview(app,bin_dir,path):raise RuntimeError('Ошибка экспорта')
        for ext in ('.pdf','.png','.cdw'):
            path.with_suffix(ext).replace(target.with_suffix(ext))
    print(target)

if __name__=='__main__':
    main()
