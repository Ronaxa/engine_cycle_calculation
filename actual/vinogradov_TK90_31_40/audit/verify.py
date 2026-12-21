from pathlib import Path
import sys
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent))
from export_blades_cdw import *
from modules.dxf.unit import unit_thickness_circle
from modules.dxf.profiles import edge_chord,profile_metal_edges
from shapely.geometry import Polygon
from shapely.affinity import translate
rows=[]
channels=[]
for i in range(10):
 p=profile(i)
 c,r=unit_thickness_circle(p)
 d=2*r
 b=p['chord']*1000
 a=p['throat_m']*1000
 ba=p['bax']*1000
 t=p['pitch']*1000
 ti=inputs.iloc[i,3]
 bd,gd=edge_chord(profile_metal_edges(p)[0])
 x=p['local_channel_x']*1000
 y=p['reduced_width']*1000
 raw=p['local_width']*1000
 alpha=p['beta_in_flow'];beta=p['beta_out_actual_flow']
 opt=(.45 if i<5 else .6)*(180/(180-alpha-beta)*np.sin(np.radians(alpha))/np.sin(np.radians(beta)))**(1/3)*(1-d/b)
 poly=Polygon(p['polygon']*1000)
 delta=poly.distance(translate(poly,yoff=t))-a
 assert poly.is_valid and abs(delta)<.001 and poly.distance(translate(poly,yoff=ti))>0
 label=('СА' if i<5 else 'РК')+str(25*(i%5))
 contact=p["throat_contacts"]; norm=contact[1]-contact[0]
 back=np.degrees(np.arctan2(norm[1],norm[0]))-p["beta_out_metal"]+p["vinogradov_section"].spec.trailing_wedge_deg/2
 np.testing.assert_allclose(back,p["gamma_back_deg"],atol=1e-8)
 rows.append([label,ti,t,b,bd,ba,stagger[i],gd,ti/b,t/b,t/bd,opt,d,100*d/b,poly.area,100*p['rLE']*1000/ba,p['rLE']*1000/d,p['rTE']*1000/d,100*p['te']*1000/a,a,delta,alpha,beta,p['beta_out_metal'],beta-p['beta_out_metal'],p['throat_angle_deg'],raw[0]/a,y[0],y[-1],p['max_reduced_expansion'],p['overall_reduced_expansion'],x[np.argmax(y/np.minimum.accumulate(y))],c[0],c[1],back,t*np.sin(np.radians(beta))/a])
 channels.extend(zip([label]*len(x),x,raw,y))
df=pd.DataFrame(rows,columns='Сечение t1 t2 b b_лист ba γ γ_лист t1/b t2/b t2/b_лист opt D D/b% F r1/ba% r1/D r2/D s2/a% a Δa Вход Выход Металл δ По_горлу a1/a aпр1 aпр2 max_лок max_вх x_расш O1 O2 γ_зат m_экв'.split())
df.to_csv(out/'sections.csv',encoding='utf-8-sig',float_format='%.8f',index=False)
pd.DataFrame(channels,columns=['Сечение','x мм','Ширина мм','Приведённая ширина мм']).to_csv(out/'channels.csv',index=False,encoding='utf-8-sig')
print(df.round(4).to_string(index=False))
