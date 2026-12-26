from linear import *
from unittest.mock import patch as replace
spec0=model.spec
def spec(i):
 p=spec0(i).copy()
 if i<5:p['rTE']=[.54,.605,.67,.73,.79][i]/2000
 return p
def changed(i,w,k):
 t=i/4
 def make(g):return build(11.25+2*t,g,w,k,7,i)
 def error(g):
  s=make(g)
  p=spec(i)
  p.update(beta_out_metal=s.spec.outlet_metal_deg,suction=analytic_walls(s,1e-6)[0],vinogradov_section=s,bax=s.spec.axial_width_m)
  return edge_chord(profile_metal_edges(p)[0])[0]-(16.78531955+4.04701487*t)
 return make(newton(error,39,tol=1e-8))
if __name__=='__main__':
 with replace.object(model,'spec',spec):
  for i,w in [(0,36),(4,43)]:
   for k in [1,1.3,2,3.15,5,8]:
    try:print(i,k,stats(changed(i,w,k)))
    except Exception as e:print(e)
def design(i):
 if i==2:return linear(2)
 with replace.object(model,'spec',spec):
  f=lambda k:changed(i,36+1.75*i,k)
  area=pd.read_csv(folder/'SA_linear.csv').area[i]
  return f(brentq(lambda k:f(k).area*1e6-area,.8,5.))
