from make_profiles import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from shapely.geometry import LineString
ink='#16344c';teal='#007c76'; rust='#bf531f'
old=base.parent/'ST_B_31_36_refined_v2'
a,b=[pd.read_csv(x/'audit.csv') for x in (old,base)]
for df,tag in [(a,'До'),(b,'После')]: df['Вариант']=tag
pd.concat([a,b]).to_csv(base/'comparison.csv',index=False,encoding='utf-8-sig')
def style(ax):
    ax.set_aspect('equal')
    ax.tick_params(length=0,labelsize=9,colors='#537080')
    ax.grid(color='#e2e9ed',lw=.65)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():sp.set_visible(False)
fig,axes=plt.subplots(1,3,figsize=(14,6))
fig.subplots_adjust(left=.04,right=.98,wspace=.14,top=.8,bottom=.15)
fig.text(.04,.92,'СА 31  /  РК 36     •     Сравнение контуров',fontsize=20,weight='bold',color=ink)
for ax,i,key,title,lim in zip(axes,[0,5,9],['SA_0','RK_0','RK_100'],['СА  ·  втулка','РК  ·  втулка','РК  ·  периферия'],[(-13,3),(-7,9),(-2,14)]):
    for folder,df,c,ls,lbl in [(base,b,teal,'-','Новый профиль'),(old,a,rust,'--','Предыдущий')]:
        pts=pd.read_csv(folder/'sections.csv')
        x,y=pts[pts.section==key][['x_mm','y_mm']].values.T
        s=1 if i==0 else -1
        u=s*(y+df.loc[i,'Ø вход мм']/2/np.tan(np.deg2rad(df.loc[i,'Установка'])))
        if folder==base:ax.fill(u,-x,color=c,alpha=.14)
        ax.plot(u,-x,color=c,ls=ls,lw=2 if folder==base else 1.45,label=lbl)
        poly=Polygon(np.c_[u,-x])
        m=maximum_inscribed_circle(poly,tolerance=1e-5)
        cx,cy=m.coords[0]
        if i==9 or folder==base:
            ax.add_patch(Circle((cx,cy),m.length,fill=False,ec=c,ls=ls,lw=1.4))
            ax.scatter(cx,cy,s=15,color=c)
    ax.set(xlim=lim,ylim=(-13.5,1))
    ax.set_title(title,color=ink,weight='bold',fontsize=15,pad=12)
    style(ax)
    ax.text(.5,-.14,{0:'Плавный поворот от входа',5:'Скругление до выходной кромки',9:'Вход Ø1,20 мм  ·  центр ниже на 0,38 мм'}[i],transform=ax.transAxes,ha='center',color=teal,fontsize=11,weight='bold')
axes[2].legend(loc='upper right',bbox_to_anchor=(1,1.39),ncol=2,frameon=False,fontsize=12)
fig.text(.04,.015,'Профили совмещены по входному фронту и оси входной кромки. Масштаб одинаковый, размеры в мм.',fontsize=11,color=ink)
fig.savefig(base/'comparison.png',bbox_inches='tight',pad_inches=.2,dpi=180)
from tip_circle import shift,fair
from modules.geometry.vinogradov import construct
def trial(inc,w,d,h,k):
    p=dict(spec(0),beta_in_metal=90+inc)
    s=fit_section(p,None,47.8,w,False)
    s=construct(p,47.8,w,s.spec.outlet_metal_deg,1)
    return fair(shift(s,p,d,2,1,h),k).blade.contour(1601)*1000
prev=pd.read_csv(old/'sections.csv')
shapes=[prev.loc[prev.section=='SA_0',['x_mm','y_mm']].values,trial(-10,26,2.58,4.45,.1),trial(-8,22,2.58,4.75,.1),build_section(0).blade.contour(1601)*1000,build_section(2).blade.contour(1601)*1000]
fig,axes=plt.subplots(1,5,figsize=(15,4.8))
fig.subplots_adjust(left=.025,right=.985,wspace=.10,top=.76,bottom=.18)
fig.text(.03,.89,'Сопловой аппарат    /    Сравнение входных участков',color=ink,weight='bold',fontsize=19)
for j,(ax,pts,title) in enumerate(zip(axes,shapes,['Было','Проба 1','Проба 2','На новом листе','Среднее сечение'])):
    x,y=pts.T
    y=y+.7/np.tan(np.deg2rad(40 if j==4 else 47.8))
    color=[rust,'#516c88','#516c88',teal,ink][j]
    ax.fill(y,-x,ec=color,fc=color+'25',lw=2)
    m=maximum_inscribed_circle(Polygon(np.c_[y,-x]),tolerance=1e-5)
    cx,cy=m.coords[0]
    ax.add_patch(Circle((cx,cy),m.length,fill=False,ec=color,lw=1.2))
    ax.scatter(cx,cy,s=12,color=color)
    ax.set(xlim=(-6.5,2.5),ylim=(-8.8,.5))
    ax.set_title(title,fontsize=13,weight='bold',color=color)
    style(ax)
    ax.text(.5,-.17,('Центр %.2f мм'%(-cy)).replace('.',','),transform=ax.transAxes,ha='center',color=color,fontsize=11)
fig.text(.03,.02,'Показаны первые 8,8 мм от входного фронта. Глубина центра окружности отсчитывается от входного фронта.',fontsize=11,color=ink)
fig.savefig(base/'options.png',dpi=180,bbox_inches='tight',pad_inches=.18)
