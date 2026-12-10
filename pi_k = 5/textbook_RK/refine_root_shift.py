from probe import *
from scipy.optimize import least_squares,minimize_scalar
from shapely.geometry import Point
p=json.loads((HERE/'parameters.json').read_text(encoding='utf8'))['sections'][0]
C=np.array(p['thickness_center_mm'])+[.3,.3];R=p['maximum_thickness_mm']/2
old=build(p)
ts=[minimize_scalar(lambda t:np.linalg.norm(evaluate(old[key],np.array([t]))[0]-C),bounds=(0,1),method='bounded').x for key in ['s','pr']]
def residual(z):
 g=build(p,z[:4]);s,pr=g['s'],g['pr'];S=evaluate(s,np.array([z[4]]))[0];P=evaluate(pr,np.array([z[5]]))[0]
 ds=evaluate(3*np.diff(s,axis=0),np.array([z[4]]))[0];dp=evaluate(3*np.diff(pr,axis=0),np.array([z[5]]))[0]
 ds/=np.linalg.norm(ds);dp/=np.linalg.norm(dp)
 poly=Polygon(g['contour'](400));gap=poly.distance(translate(poly,yoff=p['pitch']))
 return np.r_[S+P-2*C,np.linalg.norm(S-C)-R,np.dot(S-C,ds),np.dot(P-C,dp),gap-p['throat_mm']]
sol=least_squares(residual,np.r_[[2/3]*4,ts],bounds=([.15]*4+[.01,.01],[1.2]*4+[.99,.99]),max_nfev=500,xtol=1e-11,ftol=1e-11,gtol=1e-11)
g=build(p,sol.x[:4]);poly=Polygon(g['contour'](6000));mic=maximum_inscribed_circle(poly,tolerance=1e-6)
print('residual',sol.fun,'handles',sol.x[:4],'circle',list(mic.coords),'D',2*mic.length,flush=True)
assert max(abs(sol.fun))<1e-4 and poly.is_valid
(HERE/'root_circle_down_left/handles.json').write_text(json.dumps(sol.x[:4].tolist()),encoding='utf8')
