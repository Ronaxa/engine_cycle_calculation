from design import *
def case(z,i,g,w,inc,k,tw=5,wt=.18):
 s,p=make(z,i,g,w,inc,k,tw=tw)
 assert min(a.start_angle-a.end_angle for a in s.blade.pressure.segments)>0
 s=fair(s,wt,n=20)
 c=channel(s,p)
 poly=Polygon(s.blade.contour(801)*1000)
 print(z,i,g,w,inc,k,tw,*np.round([p['bax']*1000,s.spec.outlet_metal_deg-angles[i,1],s.back_angle,s.area*1e6,maximum_inscribed_circle(poly,tolerance=.001).length*2,100*(c['max_reduced_expansion']-1),c['minimum_clearance_m']*1e3,(c['minimum_clearance_m']-c['throat_m'])*1e3],3),flush=True)
if __name__=='__main__':
 for z in [36,38,40]:
  for g in [73,75,77,79]:
   for w in [10,12,14]:
    try:case(z,0,g,w,5,20,4,.07)
    except: pass
  for g in [36,37,38,39,40,41,42]:
   try:case(z,4,g,40,-4,4,6)
   except: pass
