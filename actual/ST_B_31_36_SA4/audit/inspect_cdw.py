from pathlib import Path
import sys,hashlib,shutil,tempfile
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent))
from sheet1 import *
from unittest.mock import patch
st=flow()
src=source(st)
for row,key in zip(src.rows,blades.KEYS):
 row['α₁, °'],row['β₁, °']=src.vector_angles(key,'inlet')
 row['β₂, °']=src.vector_angles(key,'outlet')[1]
path=base.parents[1]/'A1_lists'/'Лист 1 - СТ 31-36 SA4 B.cdw'
print(path,hashlib.sha256(path.read_bytes()).hexdigest())
sdk,bin_dir=h16.load_sdk()
with tempfile.TemporaryDirectory() as td,h16.kompas_session(sdk,bin_dir) as app:
 copy=Path(td)/path.name
 shutil.copyfile(path,copy)
 doc=app.GetDocuments().Open(str(copy),False,True)
 data={}
 try:
  views=sdk.IKompasDocument2D(doc).GetViewsAndLayersManager().GetViews()
  for i in [1,2]:
   view=views.GetView(i)
   sym=sdk.ISymbols2DContainer(view)
   print('scale',view.GetScale())
   for key in ['Line','Angle','Diametral']:
    coll=getattr(sym,'Get'+key+'Dimensions')()
    dims=[sdk.IDimensionText(getattr(coll,'Get'+key+'Dimension')(j)) for j in range(coll.GetCount())]
    data[key+str(i)]=[[d.GetNominalValue(),d.GetNominalText().GetStr(),bool(d.IsAutoNominalValue())] for d in dims]
    print(key,data[key+str(i)])
   g=sdk.IDrawingContainer(view)
   if i==1:
    texts=g.GetDrawingTexts()
    print("texts", [sdk.IText(texts.GetDrawingText(j)).GetTextLine(0).GetStr() for j in range(texts.GetCount())])
    blades.verify_channels(g,src,view.GetScale())
    circles=g.GetCircles()
    print("circles",circles.GetCount())
    np.testing.assert_equal(circles.GetCount(),66)
    for idx in range(6):
     offset=blades.profile_offset(src,idx)
     expected=[]
     for layer,count in (("CIRCLES",8),("PROFILE_EDGES",2),("PROFILE_DMAX",1)):
      expected.extend(src.group("CIRCLE",layer,count,idx))
     for j,e in enumerate(expected):
      circle=circles.GetCircle(idx*11+j)
      blades.near([circle.GetXc(),circle.GetYc()],np.array(e.dxf.center)[:2]+offset)
      blades.near(circle.GetRadius(),e.dxf.radius)
    curves=g.GetNurbses()
    data['curves']=[]
    for j in range(curves.GetCount()):
     obj=curves.GetNurbs(j)
     ok,points,weights,knots=obj.GetNurbsParams([],[],[])
     data['curves'].append([np.reshape(points,(-1,2)).tolist(),list(weights),list(knots),obj.GetDegree()-1])
   if i==2:
    lines=g.GetLineSegments()
    data['vectors']=[]
    for j in range(lines.GetCount()):
     l=lines.GetLineSegment(j)
     data['vectors'].append([l.GetX1(),l.GetY1(),l.GetX2(),l.GetY2()])
    data['leaders']=[]
    leaders=sym.GetLeaders()
    for j in range(leaders.GetCount()):
     shelf=sdk.ILeader(leaders.GetLeader(j)).GetTextOnShelf()
     data['leaders'].append([shelf.GetTextLine(k).GetStr() for k in range(shelf.GetCount())])
    print('leaders',data['leaders'][:12])
    print('vectors',np.round(np.array(data['vectors']).reshape(3,7,4)[:,:,2:]-np.array(data['vectors']).reshape(3,7,4)[:,:,:2],3))
  (out/'drawing.json').write_text(json.dumps(data,ensure_ascii=False))
 finally:doc.Close(sdk.constants.kdDoNotSaveChanges)

 for i in range(6):
  for j,curve in enumerate(src.splines(i)):
   pts,w,knots,d=data['curves'][i*6+j]
   blades.near(pts,curve.control_points[:,:2]+blades.profile_offset(src,i))
   blades.near(w,list(curve.weights) or np.ones(len(pts)))
   blades.near(knots,np.array(curve.knots)/curve.knots[-1])
   assert d==curve.dxf.degree
 print('verified curves, channels, circles')
