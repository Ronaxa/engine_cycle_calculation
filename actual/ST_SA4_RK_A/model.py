from pathlib import Path
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'RK_ABC'))
import design as d
import pandas as pd
from functools import lru_cache
inputs=d.inputs.copy()
@lru_cache(None)
def pair(i):
 if i<5:return d.build_section(i),d.spec(i)
 return d.build(36,i-5)
def build_section(i):return pair(i)[0]
def spec(i):return pair(i)[1]
def data():
 rows=[];xy=[]
 for i in range(10):
  s,p=pair(i)
  if i>=5:
   inputs.iloc[i,7:10]=[s.spec.stagger_deg,p['bax']*1000,s.blade.metadata['chord_m']*1000]
   d.measure(36,i-5,s,p)
  a=s.blade.contour(1601)*1000
  key=('SA_' if i<5 else 'RK_')+str(25*(i%5))
  xy.append(pd.DataFrame(dict(section=key,x_mm=a[:,0],y_mm=a[:,1])))
  rows.append({'Венец':inputs.iloc[i,0],'Вход по металлу':s.spec.inlet_metal_deg,'Выход по металлу':s.spec.outlet_metal_deg,'Ø вход мм':p['rLE']*2000,'Ø выход мм':p['rTE']*2000,'Клин вход':s.wedge,'Клин выход':s.spec.trailing_wedge_deg,'Установка':s.spec.stagger_deg,'Горло мм':s.blade.metadata['throat_m']*1000,'Dmax мм':2*d.maximum_inscribed_circle(d.Polygon(a),tolerance=.00001).length,'Площадь мм²':s.area*1e6})
 pd.DataFrame(rows).to_csv(here/'audit.csv',index=False)
 pd.concat(xy).to_csv(here/'sections.csv',index=False)
 inputs.to_csv(here/'inputs.csv',index=False)
if __name__=='__main__':data()
