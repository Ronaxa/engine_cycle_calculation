from trial import *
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
 p=sh.profile(4)
 if new:
  s=candidate(13.25,43,7)
  r,_,_,extra=check(s)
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
 channels=[src.pair(p,'СА2',False),src.pair(sh.profile(9),'РК2',False)]
 h16.add_reduced_channels(src.sp,channels,368,83.741,1.)
 a=Capture()
 bl.draw_pair(a,src,2,0)
 bl.draw_channel(a,src,2,368)
 return a.data
old=geometry(False)
new=geometry(True)
sdk,bin_dir=b.load_sdk()
def patch(v,metal):
 v.SetCurrent(True)
 g=sdk.IDrawingContainer(v);h=sdk.ISymbols2DContainer(v)
 shift=np.array([0.,-8.5]);low=np.array([0.,-146.])
 def point(obj,k,p):
  for axis,val in zip('XY',p):getattr(obj,'Set'+(k+axis if k=='Shelf' else axis+k))(float(val)/5)
 for i,(xy,curve) in enumerate(new['spline']):
  o=g.GetNurbses().GetNurbs(24+i)
  np.testing.assert_allclose(np.array(o.GetNurbsParams([],[],[])[1]).reshape(-1,2)*5,old['spline'][i][0]+shift,atol=.0001)
  assert o.SetNurbsParams(((xy+shift)/5).ravel().tolist(),list(curve.weights) or [1.]*len(xy),bl.normalized_knots(curve).tolist(),curve.dxf.degree+1,False)
  b.commit(o)
 for i,(pt,r) in enumerate(new['circle']):
  o=g.GetCircles().GetCircle(44+i)
  np.testing.assert_allclose(np.array([o.GetXc(),o.GetYc()])*5,old['circle'][i][0]+shift,atol=.001)
  point(o,'c',pt+shift);o.SetRadius(float(r/5));b.commit(o)
 for i,(pt,r,*_) in enumerate(new['arc'][:8]):
  o=g.GetArcs().GetArc(32+i)
  point(o,'c',pt+low);o.SetRadius(float(r/5));b.commit(o)
 for i,j in enumerate([6,8]):
  o=g.GetPolyLines2D().GetPolyLine2D(j)
  o.SetPoints(((new['poly'][i][0]+(low if i else shift))/5).ravel().tolist());b.commit(o)
 for i,j in enumerate([116,117,118,122]):
  o=g.GetLineSegments().GetLineSegment(j)
  for k in range(2):point(o,str(k+1),new['line'][i][k]+(low if i==3 else shift))
  b.commit(o)
 for i in range(2):
  o=h.GetDiametralDimensions().GetDiametralDimension(8+i)
  point(o,'c',new['diameter'][i][0]+shift);b.commit(o)
 for i in range(3):
  o=h.GetLineDimensions().GetLineDimension(12+i)
  for k in range(3):point(o,str(k+1),new['dim'][i][k]+shift)
  b.commit(o)
 a=bl.SheetView.__new__(bl.SheetView)
 a.sdk=sdk;a.scale=5.;a.sy=h
 for i in [14,13,12]:
  o=h.GetAngleDimensions().GetAngleDimension(i)
  o.Delete()
 for i,(origin,start,end,r,_,side,main,sub) in enumerate(new['angle']):
  if metal and i==1:end=196.35
  if metal and i<2:main+="'"
  a.angle(origin+shift,start,end,r,[(749,548),(537,441.5),(535,430.5)][i],side,main,sub)
with b.kompas_session(sdk,bin_dir) as app:
 setter=sdk.ksapi.INurbs_SetNurbsParams
 types=setter.argtypes
 setter.argtypes=[*types[:-1],ctypes.c_int32]
 try:
  for nm in ['original','angles']:
   path=folder/(nm+'_C.cdw')
   shutil.copyfile(folder/'backup'/(nm+'.cdw'),path)
   d=app.GetDocuments().Open(str(path),False,False)
   try:
    patch(b.views(sdk,d).GetView(1),nm=='angles')
    assert d.Save()
   finally:d.Close(sdk.constants.kdDoNotSaveChanges)
   with b.document(sdk,app,path) as d:
    v=b.views(sdk,d).GetView(1)
    g=sdk.IDrawingContainer(v);h=sdk.ISymbols2DContainer(v)
    for i,(xy,curve) in enumerate(new['spline']):
     obj=g.GetNurbses().GetNurbs(24+i)
     ok,pts,w,k=obj.GetNurbsParams([],[],[])
     np.testing.assert_allclose(np.array(pts).reshape(-1,2)*5,xy-[0,8.5],atol=.00001)
     np.testing.assert_allclose(w,list(curve.weights) or [1.]*len(xy))
    for j in range(12,15):
     print(nm,j,[sdk.IDimensionText(o).GetNominalText().GetStr() for o in [h.GetLineDimensions().GetLineDimension(j),h.GetAngleDimensions().GetAngleDimension(j+3)]])
   b.preview(app,bin_dir,path)
 finally:setter.argtypes=types
