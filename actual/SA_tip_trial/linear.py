from trial import *
def linear(i):
 if i==0:return model.build_section(0)
 if i==4:return candidate(13.25,43,7)
 t=i/4
 def make(g):return build(11.25+2*t,g,36+7*t,1.3+1.85*t,7,i)
 def error(g):
  s=make(g)
  p=model.spec(i).copy()
  p.update(beta_out_metal=s.spec.outlet_metal_deg,suction=analytic_walls(s,1e-6)[0],vinogradov_section=s,bax=s.spec.axial_width_m)
  return edge_chord(profile_metal_edges(p)[0])[0]-(16.78531955+4.04701487*t)
 return make(newton(error,39,tol=1e-8))
if __name__=='__main__':
 print(pd.DataFrame([check(linear(i),i)[0] for i in range(5)]).T)
