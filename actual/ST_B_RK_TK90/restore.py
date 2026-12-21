from pathlib import Path
import numpy as np,pandas as pd,ezdxf
from shapely.geometry import Polygon
from shapely.affinity import translate
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
base=Path(__file__).resolve().parent
b=base.parent/'ST_B_105'
old=base.parent/'vinogradov_TK90_31_40'
def get(folder,name):return pd.read_csv(folder/(name+'.csv'))
def points(folder,key):return get(folder,'sections').query('section==@key')[['x_mm','y_mm']].values
def groups(doc):
 out=[]
 for e in doc.modelspace():
  if e.dxftype()=='TEXT':out.append([])
  out[-1].append(e)
 return out
doc=ezdxf.readfile(b/'ST_B_31_40.dxf')
prev=groups(ezdxf.readfile(old/'ST_Vinogradov_31_40.dxf'))
m=doc.modelspace()
for group in groups(doc)[5:]:
 for e in group:m.delete_entity(e)
for group in prev[5:]:
 for e in group:m.add_foreign_entity(e,copy=True)
path=base/'SA_B_RK_TK90.dxf'
doc.saveas(path)
fresh=ezdxf.readfile(path)
assert not fresh.audit().errors
gg=groups(fresh)
assert len(gg)==10
for v,w in zip(gg,groups(ezdxf.readfile(b/'ST_B_31_40.dxf'))[:5]+prev[5:]):
 assert len(v)==len(w)
 for e,f in zip(v[1:],w[1:]):
  np.testing.assert_allclose(list(e.flattening(1e-5)),list(f.flattening(1e-5)),atol=1e-8,rtol=0)
a=get(b,'inputs');o=get(old,'inputs')
rows=[]
for i in range(5,10):
 key='RK_'+str(25*(i-5))
 p=Polygon(points(old,key))
 ti,t=a.iloc[i,3:5];width,chord=o.iloc[i,8:10]
 gap=p.distance(translate(p,yoff=t))
 assert gap>0 and p.distance(translate(p,yoff=ti))>0
 rows.append([key,width,chord,p.area,ti/chord,t/chord,gap,o.iloc[i,5],a.iloc[i,5],o.iloc[i,6],a.iloc[i,6]])
tab=pd.DataFrame(rows,columns='РК bₐ_мм b_мм F_мм² t1/b t2/b Горло_мм β1_ТК90 β1_Б β2_ТК90 β2_Б'.split())
tab.to_csv(base/'fit_105.csv',encoding='utf-8-sig',index=False)
print(tab.round(4).to_string(index=False))
pd.concat([get(b,'sections').query("section.str.startswith('SA')",engine='python'),get(old,'sections').query("section.str.startswith('RK')",engine='python')]).to_csv(base/'sections.csv',index=False,float_format='%.8f')
fig,axs=plt.subplots(2,3,figsize=(14,8))
fig.subplots_adjust(left=.035,right=.965,top=.81,bottom=.12,wspace=.04,hspace=.38)
ink='#142f42'
fig.text(.04,.925,'РК силовой турбины   /   Сравнение профилей',size=22,color=ink,weight='bold')
for i,(folder,title,col) in enumerate([(old,'Возвращённый профиль ТК90','#006d69'),(b,'Профиль варианта Б','#8195ac')]):
 fig.text(.04,.85-i*.4,title,size=15,weight='bold',color=col)
 for j,q in enumerate([0,50,100]):
  ax=axs[i,j]
  P=points(folder,'RK_'+str(q))
  xx=-P[:,1];yy=-P[:,0]
  xx-=(xx.min()+xx.max())/2
  ax.set(xlim=(-13,13),ylim=(-14.2,2.4),aspect='equal',facecolor='#f1f6f9',xticks=[],yticks=[])
  for sp in ax.spines.values():sp.set_visible(False)
  ax.fill(xx,yy,color=col,ec=ink,lw=1)
  ax.text(-12,1.1,['Втулка','Середина','Периферия'][j],color=ink,size=11,weight='bold')
  label=f'bₐ = {np.ptp(yy):.2f} мм     F = {Polygon(P).area:.2f} мм²'.replace('.',',')
  ax.text(.5,-.105,label,ha='center',transform=ax.transAxes,size=12,color=ink)
fig.text(.04,.025,'Все сечения в одном масштабе. Поток сверху вниз. Совместимость с углами варианта Б требует перепрофилирования.',size=11,color=ink)
fig.savefig(base/'RK.png',dpi=165)
fig.savefig('/tmp/prevb.png',dpi=60)
