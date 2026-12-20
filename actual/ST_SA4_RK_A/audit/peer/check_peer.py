from pathlib import Path
import sys,contextlib,io,json,hashlib
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parents[1]))
import sheet1 as s
from modules.requirements import project_checks
from modules.geometry.profiles import _profile_geometry_criteria
import numpy as np,pandas as pd
env={}
with contextlib.redirect_stdout(io.StringIO()):
 for c in json.loads(s.notebook.read_text())['cells'][:24]:
  if c['cell_type']=='code':exec(''.join(c['source']),env)
generated = s.base / 'Sheet1_SA4_RK_A_36.cdw'
manual = s.base.parents[1] / 'A1_lists/Лист 1 (финал).cdw'
if hashlib.sha256(generated.read_bytes()).hexdigest() != env['SHEET_SHA256']:
    raise ValueError('CDW генератора отличается от проверенного в ноутбуке')
if not manual.exists() or manual.read_bytes() != generated.read_bytes():
    print('Проверка относится только к CDW генератора. Ручная редакция отсутствует или отличается.')
def run(tk,st,h1,h2,hs,h4,H_IN_MM,RADIAL_CLEARANCE,TK_IN,sigtr,x,d,R,wall,blade,p_a,**kw):
 spans=[(H_IN_MM/1000,h1),(h1,h2),(h2,hs),(hs,h4)]
 ch=dict(blade_rows=pd.DataFrame([[name,*v] for name,v in zip(['СА1','РК1','СА2','РК2'],spans)],columns=['name','l_in','l_out']))
 stages=[];rads=[];metrics=[]
 for j,(row,(hin,hout),P,n) in enumerate(zip([tk,st],spans[1::2],[TK_IN['p0'],tk['pout']*sigtr],x[7:9]*1000)):
  stages.append(dict(l_c=hin,l_l=hout,delta=RADIAL_CLEARANCE,a1=row['alpha1'][0]))
  rads.append(dict(inlet=pd.DataFrame({k:row[k] for k in ('r','ca','cu')})))
  m=row['M'][0]; gamma=1/(1-R/x[6]);lam=m*np.sqrt((gamma+1)/(2+(gamma-1)*m*m))
  k=row['ca2']/row['ca']
  metrics.append(['ТК' if not j else 'СТ',n,P/1e3,row['p2'][0]/1e3,row['pout']/1e3,P/row['p2'][0],row['alpha1'][0],row['rho'][0],row['rho'][800],row['M'].max(),lam[0],lam[800],k.min(),k.max(),row['u2'][800],np.pi*n*(d/2000+hout/2)/30,6.8e-6*n*n*np.pi*(d/1000+hout)*hout,100*RADIAL_CLEARANCE/(hout-RADIAL_CLEARANCE),100*row['eta_tt'],100*row['eta_l'],100*row['eta_ts'],row['rms']])
 tests=project_checks(dict(stages=stages),ch,rads)
 mat=pd.DataFrame(metrics,columns='ступень n p0* p2 p2* π α1 ρкор ρср Mmax λкор λср κmin κmax u_линия50 u_ср σ δ/l% ηtt ηл ηts c2rms'.split())
 profiles=[];criteria=[]
 with contextlib.redirect_stdout(io.StringIO()):
  for i in range(10):
   p=s.profile(i);j=i%5
   p['relative_max_thickness']=p['maximum_thickness_m']/p['chord']
   checks=_profile_geometry_criteria(p,p,j)
   checks['затылочный угол']=5<=p['gamma_back_deg']<=15
   checks['угол горла']=abs(p['throat_angle_deg']-p['beta_out_actual_flow'])<=2
   keys=[p['kind'],25*j]
   criteria.append(dict(zip(['венец','h%'],keys),**checks))
   profiles.append(keys+[p['chord']*1e3,p['pitch']/p['chord'],100*p['te_over_throat'],100*p['relative_max_thickness'],100*(p['max_reduced_expansion']-1),p['gamma_back_deg'],p['throat_angle_deg']-p['beta_out_actual_flow'],p['minimum_clearance_m']*1e3,p['throat_m']*1e3])
 pr=pd.DataFrame(profiles,columns='венец h% b t/b s2/a% D/b% рост% затылок ошибка° просвет горло'.split())
 check=pd.DataFrame(criteria)
 for key,table in [('project_checks',tests),('stages',mat),('profiles',pr),('geometry_checks',check)]:
  print(table.round(5).to_string(index=False))
  table.to_csv(out/(key+'.csv'),encoding='utf-8-sig',index=False)
 print(check.iloc[:,2:].sum(),wall)
run(**env)
for name in ['tk','st']:
 a=env[name];r=a['r'];R=env['R'];phi=env['PHI_SA']
 dp=env['cumulative_simpson'](a['p']*a['cu']**2/(R*a['t']*r),x=r,initial=0)
 err=max(abs(dp-(a['p']-a['p'][0])))
 print(name,'radial Pa',err)
 # y = (p/P0)^(R/cp). Direct invariant of the notebook's implicit relation.
 P=env['TK_IN']['p0'] if name=='tk' else env['tk']['pout']*env['sigtr']
 y=(a['p']/P)**(R/env['x'][6])
 for key in ('cu','ca'):
  residual=a[key]/a[key][0]*(r/r[0])**(phi**2*np.cos(np.radians(a['alpha1'][0]))**2)*(y/y[0])**(-(1-phi**2)/2)-1
  print(key,max(abs(residual)))
  assert max(abs(residual))<1e-10
