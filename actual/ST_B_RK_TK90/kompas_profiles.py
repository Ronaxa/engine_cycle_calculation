from pathlib import Path
import sys,ctypes,os
import numpy as np,pandas as pd,ezdxf
from shapely import maximum_inscribed_circle
from shapely.geometry import Polygon
base=Path(__file__).resolve().parent
sys.path[:0]=[str(base.parent/'st_velocity_triangles'),str(Path(os.getenv('TURBINIS_CALC',base.parents[2]/'Turbinis-Curs'/'General Calc')))]
from kompas_view import SheetView,commit,assign,mm
from modules.kompas.runtime import load_sdk,kompas_session
from modules.kompas.blades import preview
groups=[]
for e in ezdxf.readfile(base/'SA_B_RK_TK90.dxf').modelspace():
 if e.dxftype()=='TEXT':groups.append([])
 else:groups[-1].append(e)
df=pd.read_csv(base/'sections.csv')
sdk,bin_dir=load_sdk()
setter=sdk.ksapi.INurbs_SetNurbsParams
setter.argtypes=[*setter.argtypes[:-1],ctypes.c_int32]
def draw(a):
 for j in range(5):
  x=108+j*160
  a.text((x,540),['Втулка','25 %','Середина','75 %','Периферия'][j],size=7)
 for i,group in enumerate(groups):
  k,j=divmod(i,5)
  key=('SA_' if k==0 else 'RK_')+str(25*j)
  pts=df.loc[df.section==key,['x_mm','y_mm']].values
  x,y=108+j*160,430-212*k
  offset=np.array([33*j,-38*k])
  mid=(pts.max(axis=0)+pts.min(axis=0))/2
  sign=1-2*k
  def paper(v):return (np.array(v)-mid)[...,::-1]*[sign*5,-5]+[x,y]
  for e in group:
   if e.dxftype()=='SPLINE':
    a.spline(paper(np.array(e.control_points)[:,:2]-offset),e)
   else:
    v=e.dxf
    start,end=v.start_angle,v.end_angle
    if k:start,end=-end,-start
    arc=a.g.GetArcs().Add()
    a.coords(arc,c=paper(np.array(v.center)[:2]-offset))
    commit(assign(arc,Radius=v.radius,Angle1=(start-90)%360,Angle2=(end-90)%360,Direction=False,Style=1))
  poly=Polygon(pts)
  mic=maximum_inscribed_circle(poly,tolerance=.00005)
  a.circle(paper(mic.coords[0]),mic.length*5)
  le,te=group[0].dxf,group[2].dxf
  front=paper(np.array(le.center)[:2]-offset)+[0,5*le.radius]
  rear=paper(np.array(te.center)[:2]-offset)-[0,5*te.radius]
  a.dim(front,rear,[x+63,y],2,'b','а')
  for edge,angle,side in [(le,125,1),(te,235,1)]:
   a.diameter(paper(np.array(edge.center)[:2]-offset),5*edge.radius,angle,side,21)
   if abs(edge.radius*2-.605)<1e-6:
    dims=a.sy.GetDiametralDimensions()
    dim=dims.GetDiametralDimension(dims.GetCount()-1)
    sdk.IDimensionText(dim).SetAccuracy(3)
    commit(dim)
  a.text((x,y-76),'D','max',' = '+mm(2*mic.length,3)+' мм',size=5)
  a.text((x,y-89),'F = '+mm(poly.area)+' мм²',size=5)
 for y in (527,316,106):a.line((32,y),(822,y))
 for x in (188,348,508,668):
  for Y in (106,316):a.line((x,Y),(x,Y+180))
 a.text((427,572),'Сечения лопаток силовой турбины',size=10)
 a.text((427,506),'Сопловой аппарат     /     Вариант Б     /     31 лопатка',size=7)
 a.text((427,294),'Рабочее колесо     /     ТК90     /     40 лопаток',size=7)
 a.text((427,85),'Направление потока сверху вниз. Сечения заданы в процентах высоты пера от втулки.',size=5)
 a.text((325,55),'1. Тонкими окружностями показана максимальная толщина профиля.',size=5)
 a.text((325,39),'2. Профили рабочего колеса сохраняют углы исходного расчёта ТК90.',size=5)
 a.text((325,23),'3. Совместимость с режимом варианта Б требует проверки. Чертёж эскизный.',size=5)
target=base/'ST_profiles_B_TK90.cdw'
with kompas_session(sdk,bin_dir) as app:
 docs=app.GetDocuments()
 if docs.GetItemByFilePath(str(target)):raise RuntimeError('Открыт выходной файл')
 d=docs.Add(sdk.constants.ksDocumentDrawing,False)
 try:
  doc=sdk.IKompasDocument2D(d)
  assign(sdk.IDocument2DSettings(doc.GetDocumentSettings()),AngleDimensionTextFormat=sdk.constants.ksDimTextFormatGDD,Accuracy=2,ShowTerminalZeros=False,DecimalDelimiterType=0)
  sheet=d.GetLayoutSheets().GetItem(0)
  assign(sheet.GetFormat(),Format=1,VerticalOrientation=False)
  commit(sheet)
  draw(SheetView(sdk,doc,5.,'Профили СА и РК'))
  stamp=sheet.GetStamp()
  for cell,txt in {sdk.constants.ksStScale:'5:1',1:'Профили лопаток\nсиловой турбины',2:'Курсовой проект',9:'МГТУ им. Н. Э. Баумана\nГруппа Э3-91',110:'Маклаков С.О.',111:'Новицкий Б.Б.'}.items():stamp.GetText(cell).SetStr(txt)
  stamp.Update()
  assert d.SaveAs(str(target))
 finally:d.Close(sdk.constants.kdDoNotSaveChanges)
 d=docs.Open(str(target),False,False)
 try:
  v=sdk.IKompasDocument2D(d).GetViewsAndLayersManager().GetViews().GetView(1)
  g=sdk.IDrawingContainer(v);sy=sdk.ISymbols2DContainer(v)
  counts=[o.GetCount() for o in [g.GetNurbses(),g.GetArcs(),g.GetCircles(),sy.GetLineDimensions(),sy.GetDiametralDimensions()]]
  print(v.GetScale(),counts,flush=True)
  assert counts==[10,42,10,10,20] and v.GetScale()==5
 finally:d.Close(sdk.constants.kdDoNotSaveChanges)
 assert preview(app,bin_dir,target)
