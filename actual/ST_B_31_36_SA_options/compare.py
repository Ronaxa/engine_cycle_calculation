from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from shapely import maximum_inscribed_circle
from shapely.geometry import Polygon
import pandas as pd
import numpy as np
base=Path(__file__).resolve().parent
fig,axs=plt.subplots(2,3,figsize=(14,9.3))
fig.subplots_adjust(top=.875,bottom=.07,wspace=.10,hspace=.32,left=.04,right=.96)
ink='#183950'
fig.text(.05,.95,'Сопловой аппарат    /    Профили у втулки',color=ink,weight='bold',fontsize=20)
fig.text(.05,.91,'Масштаб одинаковый. Вход сверху, выход слева. Глубина центра измерена от входного фронта, размеры в мм.',color=ink,fontsize=12)
rows=[]
for ax,tag,title,col in zip(axs.flat,['refined_v4_B','SA1','SA2','refined_v4_B','SA3','SA4'],['Исходная втулка','1   /   Установка 47,8°','2   /   Установка 45,5°','Среднее сечение','3   /   Установка 42,5°','4   /   Установка 39,5°'],['#ac572f','#446988','#007566','#657581','#326d93','#007566']):
    d=base.parent/('ST_B_31_36_'+tag)
    middle=title=='Среднее сечение'
    a=pd.read_csv(d/'audit.csv')
    r=a.iloc[2 if middle else 0].copy()
    f=pd.read_csv(d/'sections.csv')
    p=f.loc[f.section==('SA_50' if middle else 'SA_0')][['x_mm','y_mm']].values
    diam=r['Ø вход мм']
    x=p[:,1]+diam/2/np.tan(np.deg2rad(r['Установка']))
    y=-p[:,0]
    m=maximum_inscribed_circle(Polygon(np.c_[x,y]),tolerance=1e-5)
    cx,cy=m.coords[0]
    r['Центр от входа мм']=-cy
    r['Вариант']=title
    rows.append(r)
    ax.set(aspect='equal',xlim=(-13.85,2.1),ylim=(-11.8,.65))
    ax.set_axis_off()
    ax.set_title(title,loc='left',pad=6,color=col,weight='bold',fontsize=15)
    ax.fill(x,y,fc=col+'26',ec=col,lw=2.1)
    ax.add_patch(Circle((cx,cy),m.length,ec=col,fc=col+'20',lw=1.2))
    ax.plot(cx,cy,'o',ms=3,color=col)
    ax.add_patch(Circle((0,-diam/2),diam/2,ec=col,fc='none',lw=1))
    for j,(k,val) in enumerate([('Толщина',2*m.length),('Центр',-cy)]):
        ax.text(-13.3,-.9-j*1.14,k,color=ink,fontsize=11)
        ax.text(-6.5,-.9-j*1.14,('%.2f'%val).replace('.',','),ha='right',weight='bold',color=col,fontsize=11)
    ax.plot([-13.5,1.3],[-4.864]*2,color='#688399',ls=':',lw=.85,zorder=0)
fig.text(.05,.02,'Пунктир проходит через центр окружности среднего сечения СА. Рабочее колесо во всех вариантах одинаковое (B).',color=ink,fontsize=11)
for ext in ['png','pdf']:fig.savefig(base/('comparison.'+ext),dpi=185,bbox_inches='tight',pad_inches=.28)
df=pd.DataFrame(rows)
df.to_csv(base/'comparison.csv',index=False,encoding='utf-8-sig')
print(df[['Вариант','Горло мм','t/b расчёт','t/b на листе','Расширение %','Затылочный угол °']].round(4).to_string(index=False))
