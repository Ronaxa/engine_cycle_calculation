from linear import *
import sheet1 as sh,ctypes,shutil,ezdxf
from modules.kompas import blisk as b, blades as bl,h16
from collections import defaultdict
class Source(sh.SheetSource):
 def group(self,kind,layer,count,index,total=6):
  out=self.sp.query(kind+f'[layer=="{layer}"]')
  return out[:count]
class Capture:
 scale=5.
 def __init__(self): self.data=defaultdict(list)
 def __getattr__(self,key):return lambda *args,**kw:self.data[key].append(args)
def geometry(new):
 p=sh.profile(2)
 if new:
  s=linear(2)
  r,_,_,extra=check(s,2)
  p.update(extra)
  p.update(sh.channel_geometry(p,p['pitch'],p['height_in'],p['height_out']))
  su,pr=analytic_walls(s,p['discretization_error_m']/256)
  p.update(chord=s.blade.metadata['chord_m'],gamma_back_deg=s.back_angle,polygon=np.vstack((su,pr[-2::-1])))
  center,radius=sh._book_max_inscribed_circle(p['polygon'],p['discretization_error_m'])
  p.update(thickness_circle_center=center,maximum_thickness_m=2*radius)
 src=Source.__new__(Source)
 src.sp=ezdxf.new('R2010').modelspace()
 h16.add_profile_layers(src.sp.doc)
 src.dimensions=[]
 src.rows=[{'α₀, °':90}]*3
 src.vector_angles=lambda *args:(p['beta_out_actual_flow'],0)
 channels=[src.pair(p,'СА2',False),src.pair(sh.profile(7),'РК2',False)]
 h16.add_reduced_channels(src.sp,channels,255,82.741,1.)
 a=Capture()
 bl.draw_pair(a,src,1,0)
 bl.draw_channel(a,src,1,255)
 return a.data
old=geometry(False)
new=geometry(True)
sdk,bin_dir=b.load_sdk()
def patch(v,metal):
 v.SetCurrent(True)
 g=sdk.IDrawingContainer(v);h=sdk.ISymbols2DContainer(v)
 shift=np.array(g.GetNurbses().GetNurbs(12).GetNurbsParams([],[],[])[1][:2])*5-old["spline"][0][0][0];print(shift);low=np.array([0.,-147.])
 def point(obj,k,p):
  for axis,val in zip('XY',p):getattr(obj,'Set'+(k+axis if k=='Shelf' else axis+k))(float(val)/5)
 for i,(xy,curve) in enumerate(new['spline']):
  o=g.GetNurbses().GetNurbs(12+i)
  np.testing.assert_allclose(np.array(o.GetNurbsParams([],[],[])[1]).reshape(-1,2)*5,old['spline'][i][0]+shift,atol=.0001)
  assert o.SetNurbsParams(((xy+shift)/5).ravel().tolist(),list(curve.weights) or [1.]*len(xy),bl.normalized_knots(curve).tolist(),curve.dxf.degree+1,False)
  b.commit(o)
 for i,(pt,r) in enumerate(new['circle']):
  o=g.GetCircles().GetCircle(22+i)
  np.testing.assert_allclose(np.array([o.GetXc(),o.GetYc()])*5,old['circle'][i][0]+shift,atol=.001)
  point(o,'c',pt+shift);o.SetRadius(float(r/5));b.commit(o)
 for i,(pt,r,*_) in enumerate(new['arc'][:8]):
  o=g.GetArcs().GetArc(16+i)
  point(o,'c',pt+low);o.SetRadius(float(r/5));b.commit(o)
 for i,j in enumerate([3,5]):
  o=g.GetPolyLines2D().GetPolyLine2D(j)
  o.SetPoints(((new['poly'][i][0]+(low if i else shift))/5).ravel().tolist());b.commit(o)
 for i,j in enumerate([109,110,111,115]):
  o=g.GetLineSegments().GetLineSegment(j)
  for k in range(2):point(o,str(k+1),new['line'][i][k]+(low if i==3 else shift))
  b.commit(o)
 for i in range(2):
  o=h.GetDiametralDimensions().GetDiametralDimension(4+i)
  point(o,'c',new['diameter'][i][0]+shift);b.commit(o)
 for i in range(3):
  o=h.GetLineDimensions().GetLineDimension(6+i)
  for k in range(3):point(o,str(k+1),new['dim'][i][k]+shift)
  b.commit(o)
 a=bl.SheetView.__new__(bl.SheetView)
 a.sdk=sdk;a.scale=5.;a.sy=h
 for i in [8,7,6]:
  o=h.GetAngleDimensions().GetAngleDimension(i)
  o.Delete()
 for i,(origin,start,end,r,_,side,main,sub) in enumerate(new['angle']):
  if metal and i==1:end=180+linear(2).spec.outlet_metal_deg
  if metal and i<2:main+="'"
  a.angle(origin+shift,start,end,r,[(484,549),(291,441.5),(289,430.5)][i],side,main,sub)
 return shift
with b.kompas_session(sdk,bin_dir) as app:
 setter=sdk.ksapi.INurbs_SetNurbsParams
 types=setter.argtypes
 setter.argtypes=[*types[:-1],ctypes.c_int32]
 try:
  for nm in ['angles']:
   path=folder/('linear.cdw')
   shutil.copyfile(folder/'angles_C.cdw',path)
   d=app.GetDocuments().Open(str(path),False,False)
   try:
    offset=patch(b.views(sdk,d).GetView(1),nm=='angles')
    assert d.Save()
   finally:d.Close(sdk.constants.kdDoNotSaveChanges)
   with b.document(sdk,app,path) as d:
    v=b.views(sdk,d).GetView(1)
    g=sdk.IDrawingContainer(v);h=sdk.ISymbols2DContainer(v)
    for i,(xy,curve) in enumerate(new['spline']):
     obj=g.GetNurbses().GetNurbs(12+i)
     ok,pts,w,k=obj.GetNurbsParams([],[],[])
     np.testing.assert_allclose(np.array(pts).reshape(-1,2)*5,xy+offset,atol=.00001)
     np.testing.assert_allclose(w,list(curve.weights) or [1.]*len(xy))
    for j in range(6,9):
     print(nm,j,[sdk.IDimensionText(o).GetNominalText().GetStr() for o in [h.GetLineDimensions().GetLineDimension(j),h.GetAngleDimensions().GetAngleDimension(j+9)]])
   b.preview(app,bin_dir,path)
 finally:setter.argtypes=types
