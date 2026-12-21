from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

base = Path(__file__).resolve().parent
fig, axes = plt.subplots(1,3,figsize=(14,6.6))
fig.subplots_adjust(left=.045,right=.985,wspace=.12,top=.785,bottom=.19)
ink='#193448'
fig.text(.045,.911,'РК 36    /    Установка по Виноградову',fontsize=22,weight='bold',color=ink)
fig.text(.045,.848,'Центры входных кромок совмещены. Масштаб одинаковый, сетка через 2 мм.',fontsize=12,color=ink)
rows=[]
for z,color,style in [(36,'#c25219',(0,(4,2))),(1,'#007a7a','-')]:
    folder=base if z==1 else base.parent/'ST_B_31_36'
    audit=pd.read_csv(folder/'audit.csv')
    rotor=audit[audit['Венец']=='РК'].set_index('Высота %')
    rows.append(rotor.reset_index().assign(variant=folder.name))
    coords=pd.read_csv(folder/'sections.csv')
    for ax,h,title in zip(axes,[0,50,100],['Втулка','Среднее сечение','Периферия']):
        r=rotor.loc[h]
        p=coords[coords.section==f'RK_{h}']
        u=-p.y_mm-r['Ø вход мм']/2/np.tan(np.deg2rad(r['Установка']))
        v=-p.x_mm
        ax.set(xlim=(-5,14),ylim=(-14,1),aspect='equal',xticks=range(-4,15,2),yticks=range(-14,1,2))
        ax.grid(color='#e2e9ed',lw=.7)
        ax.tick_params(length=0,labelsize=9,colors='#537080')
        for s in ax.spines.values():s.set_visible(False)
        ax.set_title(title,fontsize=15,weight='bold',color=ink,pad=10)
        ax.fill(u,v,color=color,alpha=.09)
        ax.plot(u,v,color=color,ls=style,lw=2,label='Исходный' if z==36 else 'По βуст',zorder=5 if z==36 else 4)
        caption=f"βуст = {r['Установка']:.2f}°     F = {r['Площадь мм²']:.2f} мм²"
        ax.text(.5,-.17 if z==36 else -.265,caption.replace('.',','),transform=ax.transAxes,ha='center',color=color,fontsize=12)
axes[0].legend(loc='upper left',bbox_to_anchor=(2.22,1.48),ncol=2,frameon=False,fontsize=13)
pd.concat(rows).sort_values(['Высота %','Z'],ascending=[True,False]).to_csv(base/'comparison.csv',index=False,encoding='utf-8-sig')
for ext in ['png','pdf']:
    fig.savefig(base/f'compare.{ext}',dpi=180,bbox_inches='tight',pad_inches=.23)
