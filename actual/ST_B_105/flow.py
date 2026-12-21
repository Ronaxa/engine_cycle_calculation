import json,contextlib,io
with contextlib.redirect_stdout(io.StringIO()):
 from pathlib import Path
 import sys
 notebook=Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Documents'/'manual_B_alpha_const_pi5_03.ipynb'
 for c0 in json.load(open(notebook))['cells'][:22]:
  if c0['cell_type']=='code':exec(''.join(c0['source']))
angles=[]
for q in np.linspace(0,1,5):
 angles.append([np.interp(st[r][0]+q*(st[r][-1]-st[r][0]-RADIAL_CLEARANCE),st[r],st[a]) for r,a in [('r','beta1'),('r2','beta2')]])
print(angles)
np.savetxt('angles.csv',angles,delimiter=',',header='beta1,beta2',comments='')
print(st['alpha1'][0])
