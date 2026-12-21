from design import *
def case(z,i,g,w,inc,k=1,wt=.7):
 s,p=make(z,i,g,w,inc,k)
 assert min(a.start_angle-a.end_angle for a in s.blade.pressure.segments)>0
 s=fair(s,wt,n=16)
 c=channel(s,p)
 poly=Polygon(s.blade.contour(501)*1000)
 print(z,i,g,w,inc,k,*np.round([p['bax']*1000,s.spec.outlet_metal_deg-angles[i,1],s.back_angle,s.area*1e6,maximum_inscribed_circle(poly,tolerance=.001).length*2,100*(c['max_reduced_expansion']-1),c['minimum_clearance_m']*1e3],2),flush=True)
for z in [38]:
 for i,(g,w,inc) in enumerate([(83,24,3),(69,26,2),(58,29,1),(46,33,-1),(39,40,-4)]):
  for k in [.2,.5,1,2,4,8]:
   try:case(z,i,g,w,inc,k)
   except Exception as e: print(i,k,type(e),str(e)[:50])
