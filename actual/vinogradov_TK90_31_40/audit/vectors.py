from pathlib import Path
import sys
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent))
from export_blades_cdw import *
st=flow()
src=source(st)
rows=[]
for j,key in enumerate(blades.KEYS):
 for side in ['inlet','outlet']:
  c,w=[src.velocity[key,side,v] for v in ['C','W']]
  rows.append([key,side,*[np.linalg.norm(v) for v in [c,w,c-w]],*src.vector_angles(key,side)])
print(st['rpm'],np.max(st['M'],axis=1),st['rms'],src.rho)
print(pd.DataFrame(rows))
pd.DataFrame(rows,columns=['Сечение','Сторона','С','W','u','α','β']).to_csv(out/'triangles.csv',index=False,encoding='utf-8-sig')
sdk,bin_dir=h16.load_sdk()
with h16.kompas_session(sdk,bin_dir) as app:
 doc=app.GetDocuments().Open(str(base/'Sheet1_ST_31_40.cdw'),False,True)
 try:
  views=sdk.IKompasDocument2D(doc).GetViewsAndLayersManager().GetViews()
  for i in [1,2]:
   view=views.GetView(i)
   sym=sdk.ISymbols2DContainer(view)
   print('scale',view.GetScale())
   for key in ['Line','Angle','Diametral']:
    coll=getattr(sym,'Get'+key+'Dimensions')()
    vals=[sdk.IDimensionText(getattr(coll,'Get'+key+'Dimension')(j)).GetNominalValue() for j in range(coll.GetCount())]
    print(key,np.round(vals,5))
 finally:doc.Close(sdk.constants.kdDoNotSaveChanges)
