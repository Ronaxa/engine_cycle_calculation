from trial import folder,np,pd
from modules.kompas import blisk as b
import ezdxf, ctypes, shutil, tempfile
sdk,bin_dir=b.load_sdk()
name='СА СТ — вариант В'
dest=folder.parents[1]/'A1_lists'/(name+'.cdw')
rows=pd.read_csv(folder/'SA_C.csv')
walls=list(ezdxf.readfile(folder/'SA_C.dxf').modelspace())
expected=[]
with tempfile.TemporaryDirectory() as tmp,b.kompas_session(sdk,bin_dir) as app:
 path=folder.__class__(tmp)/'SA_C.cdw'
 with b.document(sdk,app) as d:
  doc=sdk.IDrawingDocument(d)
  sheet=d.GetLayoutSheets().GetItem(0)
  b.assign(sheet.GetFormat(),Format=2,VerticalOrientation=False)
  b.commit(sheet)
  setter=sdk.ksapi.INurbs_SetNurbsParams
  types=setter.argtypes
  setter.argtypes=[*types[:-1],ctypes.c_int32]
  try:
   for i,(x,y) in enumerate([(178,357),(356,357),(544,357),(201,155),(403,155)]):
    r=rows.iloc[i]
    label=['Втулка','25 % высоты','Среднее сечение','75 % высоты','Периферия'][i]
    a=b.View(sdk,doc,10.,label,x,y)
    mid=-[67,59,66,73,80][i]
    a.title(mid,19,label,6)
    a.title(mid,7,f'b = {r.b:.2f}     bа = {r.ba:.2f}     F = {r.area:.2f} мм²'.replace('.',','),4)
    for wall in walls[2*i:2*i+2]:
     pts=np.array(wall.control_points)[:,:2].flatten().tolist()
     weights=list(wall.weights)
     knots=(np.array(wall.knots)/wall.knots[-1]).tolist()
     obj=a.g.GetNurbses().Add()
     if not obj.SetNurbsParams(pts,weights,knots,3,False): raise ValueError(label)
     b.commit(b.assign(obj,Style=1))
     expected.append((pts,weights,knots))
  finally:setter.argtypes=types
  t=b.View(sdk,doc,1.,'Пояснения',0.,0.)
  t.title(304,397,'Сечения лопатки соплового аппарата силовой турбины',8)
  for j,txt in enumerate(['Вариант В','Число лопаток  31','Fпер / Fвт = 1,50','b — хорда профиля','bа — осевая ширина','F — площадь сечения']):
   t.title(503,151-j*13,txt,6 if not j else 5)
  stamp=sheet.GetStamp()
  stamp.GetText(sdk.constants.ksStScale).SetStr('10:1')
  stamp.GetText(2).SetStr('СА СТ — вариант В')
  stamp.GetText(sdk.constants.ksStPartNumber).SetStr('Сечения лопатки СА')
  stamp.Update()
  if not d.SaveAs(str(path)):raise RuntimeError('SaveAs')
 with b.document(sdk,app,path) as saved:
  views=b.views(sdk,saved)
  for i in range(5):
   v=views.GetView(i+1)
   assert v.GetScale()==10
   curves=sdk.IDrawingContainer(v).GetNurbses()
   assert curves.GetCount()==2
   for j in range(2):
    ok,*params=curves.GetNurbs(j).GetNurbsParams([],[],[])
    assert ok
    for actual,ref in zip(params,expected[2*i+j]):np.testing.assert_allclose(actual,ref,atol=1e-8)
 print('Verified',dest,flush=True)
 shutil.copyfile(path,dest)
 preview=b.preview(app,bin_dir,path)
 if preview:shutil.copyfile(preview,folder/'sheet.png')
