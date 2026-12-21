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
fig,axs=plt.subplots(2,2,figsize=(12,9.3))
fig.subplots_adjust(top=.87,bottom=.07,wspace=.04,hspace=.29,left=.02,right=.98)
ink='#183950'
fig.text(.065,.945,'Периферия РК    /    36 лопаток',color=ink,weight='bold',fontsize=20)
fig.text(.065,.905,'Единый масштаб. Вписанная окружность показывает максимальную толщину. Все размеры в мм.',color=ink,fontsize=11)
rows=[]
for ax,tag,title,col in zip(axs.flat,['v3','v4_A','v4_B','v4_C'],['Исходный профиль','A   /   Прежняя ширина','B   /   Более плавное корытце','C   /   Затылочный угол до 15°'],['#ac572f','#446988','#007566','#365c8c']):
    d=base.parent/('ST_B_31_36_refined_'+tag)
    a=pd.read_csv(d/'audit.csv')
    r=a.iloc[-1].copy()
    f=pd.read_csv(d/'sections.csv')
    p=f.loc[f.section=='RK_100',['x_mm','y_mm']].values
    diam=r['Ø вход мм']
    x=-p[:,1]-diam/2/np.tan(np.deg2rad(r['Установка']))
    y=-p[:,0]
    m=maximum_inscribed_circle(Polygon(np.c_[x,y]),tolerance=1e-5)
    cx,cy=m.coords[0]
    r['Центр от входа мм']=-cy
    r['Корень / периферия']=a.iloc[5]['Площадь мм²']/r['Площадь мм²']
    r['Вариант']=tag
    rows.append(r)
    ax.set(aspect='equal',xlim=(-2.1,14.9),ylim=(-11.2,.7))
    ax.set_axis_off()
    ax.set_title(title,loc='left',pad=6,color=col,weight='bold',fontsize=15)
    ax.fill(x,y,fc=col+'26',ec=col,lw=2.1)
    ax.add_patch(Circle((cx,cy),m.length,ec=col,fc=col+'20',lw=1.2))
    ax.plot(cx,cy,'o',ms=3,color=col)
    ax.add_patch(Circle((0,-diam/2),diam/2,ec=col,fc='none',lw=1))
    ax.plot([-1.45,-1.45],[0,-r['Ширина мм']],lw=1,color='#839aa8')
    for v in [0,-r['Ширина мм']]:ax.plot([-1.7,-1.2],[v,v],color='#839aa8',lw=1)
    ax.text(-1.75,-r['Ширина мм']/2,('%.2f'%r['Ширина мм']).replace('.',','),color=ink,rotation=90,ha='center',va='center',backgroundcolor='white')
    for j,(k,val) in enumerate([('Вход Ø',diam),('Толщина',2*m.length),('Центр от входа',-cy)]):
        ax.text(6,-.45-j*1.03,k,color=ink,fontsize=11)
        ax.text(13.7,-.45-j*1.03,('%.2f'%val).replace('.',','),ha='right',weight='bold',color=col,fontsize=11)
for ext in ['png','pdf']:fig.savefig(base/('comparison.'+ext),dpi=185,bbox_inches='tight',pad_inches=.28)
df=pd.DataFrame(rows)
df.to_csv(base/'comparison.csv',index=False,encoding='utf-8-sig')
print(df[['Вариант','Корень / периферия','Горло мм','t/b на листе','Расширение %','Затылочный угол °']].round(4).to_string(index=False))
