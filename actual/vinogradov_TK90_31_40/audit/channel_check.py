from pathlib import Path
import sys
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent))
from export_blades_cdw import *
import shapely as sh
import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,2,figsize=(12,4.7))
data=[]
for i in range(10):
 p=profile(i)
 su,pr=analytic_walls(p['vinogradov_section'],p['discretization_error_m']/16)
 pr=pr+[0,p['pitch']]
 a,b=map(sh.LineString,[su,pr])
 x=np.linspace(0,p['throat_x_m'],481)
 lo=np.interp(x,*su.T);hi=np.interp(x,*pr.T)
 for _ in range(31):
  mid=.5*(lo+hi);pt=sh.points(x,mid)
  d1=sh.distance(a,pt);d2=sh.distance(b,pt)
  lo=np.where(d1<d2,mid,lo);hi=np.where(d1>=d2,mid,hi)
 raw=(d1+d2)*1000
 y=raw*(1+x/p['bax']*(p['height_out']/p['height_in']-1))
 end=(y/np.minimum.accumulate(y)).argmax();start=y[:end+1].argmin()
 data.append([i,x[start]*1000,x[end]*1000,y[start],y[end],y[end]/y[start],max(y)/y[0],max(raw/np.minimum.accumulate(raw))])
 if i%5 in [0,2,4]:
  ax=axs[i//5]
  ax.plot(x*1000,y,label=['Втулка','Середина','Периферия'][i%5//2],c=['#b3511c','#0a7f75','#224f83'][i%5//2],lw=2.2)
  if i==5:ax.scatter(x[[start,end]]*1000,y[[start,end]],color='#b3511c',s=32)
for ax,t in zip(axs,['Сопловой аппарат','Рабочее колесо']):
 ax.set_title(t,loc='left',fontweight='bold')
 ax.set_xlabel('Осевая координата до горла, мм')
 ax.set_ylabel('Приведённая ширина, мм')
 ax.grid(alpha=.22);ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False)
fig.tight_layout()
fig.savefig(out/'channels.png',dpi=180)
df=pd.DataFrame(data,columns=['i','x1','x2','min','max','local','inlet','raw'])
print(df.round(6))
df.to_csv(out/'expansion.csv',index=False)
