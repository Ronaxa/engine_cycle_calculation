from trial import *
from modules.kompas import blisk as b
sdk,bin_dir=b.load_sdk()
with b.kompas_session(sdk,bin_dir) as app:
 for nm in ['original','angles']:
  path=folder/'backup'/(nm+'.cdw')
  print('open',app.GetDocuments().GetItemByFilePath(str(folder.parents[1]/'A1_lists/Лист 1 (финал).cdw')))
  with b.document(sdk,app,path) as d:
   v=b.views(sdk,d).GetView(1)
   g=sdk.IDrawingContainer(v);h=sdk.ISymbols2DContainer(v)
   for c in [g.GetNurbses(),g.GetLineSegments(),g.GetCircles(),g.GetArcs(),h.GetLineDimensions(),h.GetAngleDimensions(),h.GetDiametralDimensions()]:
    print(c.GetCount(),end=' ')
   print()
   for i in [12,13,14]:
    for o in [h.GetLineDimensions().GetLineDimension(i),h.GetAngleDimensions().GetAngleDimension(i)]:
     print(i, sdk.IDimensionText(o).GetNominalText().GetStr(),np.round([getattr(o,'Get'+x)()*5 for x in ('X1','Y1','X2','Y2','X3','Y3')],2))
   for i in [12,13,14]:
    o=h.GetAngleDimensions().GetAngleDimension(i);print(i,o.GetShelfX()*5,o.GetShelfY()*5,sdk.IDimensionText(o).IsAutoNominalValue())
   if nm=='angles':continue
   for i in range(32,48):
    o=g.GetArcs().GetArc(i);print(i, np.round([o.GetXc()*5,o.GetYc()*5,o.GetRadius()*5,o.GetAngle1(),o.GetAngle2()],2))
   for i in range(24,30):
    obj=g.GetNurbses().GetNurbs(i)
    print(i,np.round(np.array(obj.GetNurbsParams([],[],[])[1]).reshape(-1,2)[[0,-1]]*5,2))
   for i in range(127):
    o=g.GetLineSegments().GetLineSegment(i)
    if i>=116: print(i,*np.round([o.GetX1()*5,o.GetY1()*5,o.GetX2()*5,o.GetY2()*5],1))
   for i in range(10):
    o=g.GetPolyLines2D().GetPolyLine2D(i)
    print(i,np.round(np.array(o.GetPoints()).reshape(-1,2)[[0,-1]]*5,1))
