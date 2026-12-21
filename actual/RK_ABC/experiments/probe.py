from design import *
def case(z,i,g,w,inc,k=1,wt=.7):
 s,p=make(z,i,g,w,inc,k)
 assert min(a.start_angle-a.end_angle for a in s.blade.pressure.segments)>0
 s=fair(s,wt,n=16)
 c=channel(s,p)
 poly=Polygon(s.blade.contour(501)*1000)
 print(z,i,g,w,inc,k,*np.round([p['bax']*1000,s.spec.outlet_metal_deg-angles[i,1],s.back_angle,s.area*1e6,maximum_inscribed_circle(poly,tolerance=.001).length*2,100*(c['max_reduced_expansion']-1),c['minimum_clearance_m']*1e3],2),flush=True)
for g in [65,68,71,74,77,80]:
 for w in [10,16,22,28]:
  for k in [1,5]:
   try:case(38,0,g,w,5,k)
   except: pass
