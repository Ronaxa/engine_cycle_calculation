from pathlib import Path
import sys,re
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent))
from sheet1 import *
from scipy.interpolate import BSpline
from shapely.geometry import Polygon,LineString
from shapely.ops import nearest_points
from shapely import maximum_inscribed_circle
D=json.loads((out/'drawing.json').read_text())
st=flow()
ref=pd.read_csv(base/'audit.csv')
def vals(key):return np.array([a for a,t,auto in D[key] if auto])
ang=vals('Angle1').reshape(6,3)
tri=vals('Angle2').reshape(3,4)
lines=vals('Line1').reshape(6,3)
diam=vals('Diametral1').reshape(6,2)
vec=np.array(D['vectors']).reshape(3,7,4)[:,1:]
speed=vec[:,:,2:]-vec[:,:,:2]
labels=np.array([float(re.search(r'=([\d,]+)',row[0]).group(1).replace(',','.')) for row in D['leaders'][1::2]]).reshape(3,6)
near=lambda a,b,tol=1.e-6:np.testing.assert_allclose(a,b,rtol=0,atol=tol)
near(np.linalg.norm(speed,axis=2),labels,.05001)
near(speed[:,::3],speed[:,1::3]+speed[:,2::3])
def angle(v,sign=1):return np.degrees(np.arctan2(abs(v[1]),sign*v[0]))
def sample(row):
 pts,w,k,d=row
 h=np.c_[np.array(pts)*np.array(w)[:,None],w]
 sp=BSpline(k,h,d)
 t=np.unique(k)
 v=sp(np.unique(np.linspace(t[:-1],t[1:],601).T.flatten()))
 return v[:,:2]/v[:,2:]
table=[]
for j,i in enumerate([0,5,2,7,4,9]):
 col,rot=divmod(j,2)
 r=ref.iloc[i]
 sgn=1 if rot else -1
 c1,w1,u1,c2,w2,u2=speed[col]
 x1=.0525+col*.009
 x2=.0525+col*.010
 val=lambda x,key:np.interp(x,st['r' if x==x1 and key[-1]!='2' else 'r2'],st[key])
 near([angle(c1,-1),angle(w1,-1),angle(c2),angle(w2)],tri[col])
 near([90,tri[col,0]] if not rot else tri[col,[1,3]],ang[j,:2])
 omega=st['rpm']*np.pi/30
 near([-c1[0],-c1[1],-u1[0],-c2[0],-c2[1],-u2[0]],[val(x1,'cu'),val(x1,'ca'),x1*omega,val(x2,'cu2'),val(x2,'ca2'),x2*omega],1e-4)
 curves=D['curves'][j*6:j*6+6]
 p=np.array(curves[4][0])
 chord=p[-1]-p[0]
 gamma=angle(chord,sgn)
 metal=[angle(p[0]-p[1],sgn),angle(p[-1]-p[-2],sgn)]
 near(gamma,ang[j,2])
 near(metal,[r['Вход по металлу'],r['Выход по металлу']])
 sides=[np.array(e[0]) for e in curves[:2]]
 for k,ray in enumerate([[angle(z[3]-z[2],-sgn) for z in sides],[angle(z[-3]-z[-4],sgn) for z in sides]]):
  near(np.mean(ray),metal[k],.0001)
  near(np.ptp(ray),r[['Клин вход','Клин выход'][k]],.0001)
 su,pr,ns,npr,cam,ncam=map(sample,curves)
 near(ns-su,np.tile(ns[0]-su[0],(len(su),1)))
 near(npr-pr,np.tile(ns[0]-su[0],(len(pr),1)))
 pitch=np.linalg.norm(ns[0]-su[0])
 poly=Polygon(np.vstack([su,pr[::-1]]))
 other=Polygon(np.vstack([ns,npr[::-1]]))
 assert poly.is_valid and other.is_valid and poly.contains(LineString(cam))
 ba=poly.bounds[3]-poly.bounds[1]
 near(lines[j],[np.linalg.norm(chord),pitch,ba],.0001)
 near(pitch,2*np.pi*(52.5+col*(10 if rot else 9.15))/(36 if rot else 31))
 near(diam[j],r[['Ø вход мм','Ø выход мм']].to_numpy(dtype=float))
 le=p[0]+(p[1]-p[0])/np.linalg.norm(p[1]-p[0])*diam[j,0]/2
 te=p[-1]+(p[-2]-p[-1])/np.linalg.norm(p[-2]-p[-1])*diam[j,1]/2
 near(angle(te-le,sgn),r['Установка'])
 for end,center,rad in [(0,le,diam[j,0]/2),(-1,te,diam[j,1]/2)]:
  for side in [su,pr]:
   near(np.linalg.norm(side[end]-center),rad)
 gap=poly.distance(other)
 near(gap,r['Горло мм'],.0001)
 contacts=nearest_points(poly,other)
 xg=poly.bounds[3]-sum(x.y for x in contacts)/2
 h1,h2=(18,20) if rot else (17.5,18.3)
 eff=np.degrees(np.arcsin(gap/pitch))
 effh=eff*(h1+(h2-h1)*xg/ba)/h2
 near(effh,ang[j,1],.005)
 m=maximum_inscribed_circle(poly,tolerance=.00001)
 near(2*m.length,r['Dmax мм'],.0001)
 near(poly.area,r['Площадь мм²'],.001)
 m1=np.interp(.0525+col*.00915,st['r'],st['M'][0])
 m2=np.interp(x2,st['r2'],st['M'][3])
 tmp=profile(i)
 x=tmp['local_channel_x']*1000
 y=tmp['reduced_width']*1000
 raw=tmp['local_width']*1000
 end=np.argmax(y/np.minimum.accumulate(y));start=np.argmin(y[:end+1])
 table.append([r['Венец'],i%5*25,*ang[j,:2],*metal,metal[0]-ang[j,0],ang[j,1]-metal[1],gamma,r['Установка'],angle(w1+w2) if rot else None,eff,effh,gap,pitch,ba,np.linalg.norm(chord),pitch/np.linalg.norm(chord),2*m.length,poly.area,raw[0]/gap,max(y)/y[0],x[start],x[end],y[start],y[end],max(y/np.minimum.accumulate(y)),m2 if rot else m1])
df=pd.DataFrame(table,columns='Венец h% Вх Вых МетВх МетВых i δ γ AB βm Плоск С_выс a t ba b t/b D F вход/a max/вход x1 x2 a1 a2 лок Mвых'.split())
df.to_csv(out/'angles.csv',index=False,encoding='utf-8-sig')
print(df.T.round(5).to_string())
print('velocities',np.linalg.norm(speed,axis=2))
