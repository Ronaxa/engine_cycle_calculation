from pathlib import Path
import sys
dest=Path(__file__).resolve().parent
sys.path.insert(0,str(dest.parent/'ST_B_31_36_SA4'))
from make_profiles import *
from tip_circle import fair
from modules.geometry.vinogradov import construct,analytic_walls
from modules.geometry.profiles import channel_geometry
from scipy.optimize import newton
from math import sin,cos,radians,sqrt
old=pd.read_csv(base/'audit.csv').iloc[5:].reset_index(drop=True)
goals={36:[15.55,15.25,15.05],38:[14.60,14.35,14.2],40:[14,13.8,13.6]}
def chord(z,i):return np.interp(i,[0,2,4],goals[z])-({36:0,38:.035,40:.05}[z] if i==1 else 0)
def make(z,i,g,w,inc,k=1.,out=None,tw=5):
 b=chord(z,i)
 p,row=par(5+i,g,10,z)
 p["trailing_wedge_deg"]=tw
 if i==4:p['rLE']=.00055
 p['beta_in_metal']+=inc
 u,v=radians(p['beta_in_metal']),radians(g)
 r,t=1000*p['rLE'],1000*p['rTE']
 def section(o):
  a=radians(o)
  dx=r*sin(u)+t*sin(a);dy=r*cos(u)-t*cos(a)
  l=dx*sin(v)-dy*cos(v)
  p['bax']=(r+t+(sqrt(l*l+b*b-dx*dx-dy*dy)-l)*sin(v))/1000
  return construct(p,g,w,o,k)
 goal=angles[i,1]
 if out is None:out=newton(lambda x:section(x).angle-goal,goal,tol=1e-8,maxiter=12)
 return section(out),p
def channel(s,p):
 tol=p['bax']/160**2
 su,pr=analytic_walls(s,tol)
 d=dict(p,kind='РК',te=2*p['rTE'],suction=su,pressure=pr,polygon=np.vstack((su,pr[-2::-1])),discretization_error_m=tol,throat_vinogradov_m=s.blade.metadata['throat_m'],throat_book_contacts=s.contacts,beta_out_flow=p['beta_out_actual_flow'])
 return channel_geometry(d,p['pitch'],.018,.020)
def build(z,i):
 g,w,inc,k,tw=[(73,10,5,20,4),(64,17,4,5,4),(56,25,2,4,4),(46,34,-1,4,5),({36:37,38:39.3,40:41.5}[z],40,-4,3,6)][i]
 s,p=make(z,i,g,w,inc,k,tw=tw)
 assert min(a.start_angle-a.end_angle for a in s.blade.pressure.segments)>0
 return fair(s,.07 if i==0 else .18,n=20),p
def measure(z,i,s,p):
 from modules.dxf.profiles import edge_chord,profile_metal_edges
 blade=s.blade
 pr=blade.pressure.segments
 le,te=blade.leading_edge,blade.trailing_edge
 su=blade.suction.segments[0]
 controls=[(le,1),(su,1),(te,1),*[(e,-1) for e in reversed(pr)]]
 for (u,m),(v,n) in zip(controls,controls[1:]+controls[:1]):
  e,f=int(m==1),int(n==-1)
  np.testing.assert_allclose(u.evaluate(e),v.evaluate(f),atol=1e-10)
  du,dv=m*u.evaluate(e,1),n*v.evaluate(f,1)
  np.testing.assert_allclose(du/np.linalg.norm(du),dv/np.linalg.norm(dv),atol=1e-7)
 c=channel(s,p)
 assert c['geometry_valid'] and abs(c['angle_error_deg'])<1e-6
 pts=blade.contour(2001)*1000
 poly=Polygon(pts)
 t=p['pitch']*1000
 ti=np.pi*(105+9*i)/z
 gap=poly.distance(translate(poly,yoff=t))
 gap2=poly.distance(translate(poly,yoff=ti))
 assert poly.is_valid and gap2>0 and abs(gap-1000*c['throat_m'])<.0001
 metal=s.spec.outlet_metal_deg
 coords=profile_metal_edges(dict(p,suction=analytic_walls(s,1e-7)[0],beta_out_metal=metal))[0]
 b,gamma=edge_chord(coords)
 ba=1000*p['bax']
 assert abs(b-chord(z,i))<1e-7
 mic=maximum_inscribed_circle(poly,tolerance=.00005)
 cx,cy=mic.coords[0]
 a=angles[i]
 data=[z,i*25,b,ba,gamma,s.spec.stagger_deg,old.loc[i,'βm °'],t,ti,b/t,t/b,ti/b,poly.area,2*mic.length,2000*p['rLE'],2000*p['rTE'],a[0],p['beta_in_metal'],p['beta_in_metal']-a[0],a[1],metal,a[1]-metal,s.wedge,s.spec.trailing_wedge_deg,s.back_angle,gap,gap2,c['throat_angle_deg'],100*(c['max_reduced_expansion']-1),200000*p['rTE']/gap,1000*blade.metadata['chord_m'],cx,cy]
 return data,pts,coords,s.contacts*1000,[segment(e,m==-1) for e,m in controls],c
def save():
 import ezdxf
 sys.path.insert(0,str(base.parent/'six_sections_updated'))
 from export_dxf import add_contour
 rows=[];xy=[];arr={}
 for z in goals:
  doc=ezdxf.new('R2010');doc.units=4
  m=doc.modelspace()
  for i in range(5):
   d,pts,ch,contacts,edges,c=measure(z,i,*build(z,i))
   rows.append(d)
   key=f'Z{z}_{25*i}'
   arr[key]=pts;arr[key+'ch']=ch;arr[key+'gap']=contacts
   arr[key+'width']=1000*np.c_[c['local_channel_x'],c['reduced_width']]
   xy.append(pd.DataFrame(dict(Z=z,h_pct=25*i,axial_mm=pts[:,0],tangential_mm=pts[:,1])))
   off=np.array([i*36,0])
   m.add_text(key+'%',height=1.6).set_placement(off+[0,5])
   doc.layers.add(key)
   for j in [0,1]:
    add_contour(m,{'curves':edges},lambda a:np.stack([a[...,1]+j*d[7],-a[...,0]],axis=-1)+off,1,key)
  doc.set_modelspace_vport(height=50,center=(77,-5))
  path=dest/f'RK_{z}.dxf'
  doc.saveas(path)
  chk=ezdxf.readfile(path)
  assert not chk.audit().errors and len(chk.modelspace().query('SPLINE'))==10
 df=pd.DataFrame(rows,columns='Z h% b ba γ AB βm t t_in b/t t/b t_in/b F Dmax Ø1 Ø2 β1 β1л i β2 β2л δ клин1 клин2 затылок горло зазор_при_t_in βгорло рост% s2/a% b_расч X_Dmax Y_Dmax'.split())
 for z,q in df.groupby('Z'):
  assert (np.diff(q[['b','ba','F','Dmax','b_расч']],axis=0)<0).all()
  assert 1.5<q.F.iloc[0]/q.F.iloc[-1]<2
  print(q.round(3).to_string(index=False))
 df.to_csv(dest/'compare.csv',index=False,encoding='utf-8-sig',float_format='%.7f')
 pd.concat(xy).to_csv(dest/'coordinates.csv',index=False,float_format='%.8f')
 np.savez_compressed(dest/'shapes.npz',**arr)
if __name__=='__main__':save()
