from make_profiles import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from shapely.geometry import LineString
ink='#16344c';teal='#007c76'; rust='#bf531f'
old=base.parent/'ST_B_31_36_refined'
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
        if i==0 or folder==base:
            ax.add_patch(Circle((cx,cy),m.length,fill=False,ec=c,ls=ls,lw=1.4))
            ax.scatter(cx,cy,s=15,color=c)
        if i==0 and folder==base:
            ax.hlines(-4.864,-11,2,color=teal,ls=':',lw=1)
        if i and folder==base:
            z=-df.loc[i,"Ширина мм"]*.75
            xx=poly.intersection(LineString([(-30,z),(30,z)])).bounds[2]
            ax.annotate('+0,34 мм',xy=(xx,z),xytext=((4,-7.2) if i==5 else (9.5,-4.5)),arrowprops=dict(arrowstyle='->',color=teal),color=teal,fontsize=12,weight='bold')
    ax.set(xlim=lim,ylim=(-13.5,1))
    ax.set_title(title,color=ink,weight='bold',fontsize=15,pad=12)
    style(ax)
    ax.text(.5,-.14,{0:'Центр поднят на 1,57 мм',5:'Площадь 38,75 мм²',9:'Площадь 25,61 мм²'}[i],transform=ax.transAxes,ha='center',color=teal,fontsize=13,weight='bold')
axes[2].legend(loc='upper right',bbox_to_anchor=(1,1.39),ncol=2,frameon=False,fontsize=12)
fig.text(.04,.015,'Центры входных кромок совмещены. Масштаб одинаковый, размеры в мм.',fontsize=11,color=ink)
fig.savefig(base/'comparison.png',bbox_inches='tight',pad_inches=.2,dpi=180)
blade=build_section(9).blade
def xy(v):return -np.array(v)[...,::-1]
A,B=[xy(e.center*1000) for e in (blade.leading_edge,blade.trailing_edge)]
K,C=[xy(blade.metadata[k]) for k in ('K_mm','Dmax_center_mm')]
assert abs(C[1]-K[1])<1e-8
np.testing.assert_allclose(np.degrees(np.arctan2(np.abs([A[1]-K[1],B[1]-K[1]]),np.abs([A[0]-K[0],B[0]-K[0]]))),angles[4],atol=1e-7)
fig,ax=plt.subplots(figsize=(11,6.6))
style(ax)
ax.set(xlim=(-2.2,14),ylim=(-10.4,.8))
ax.set_title('РК   /   Периферия     •     Построение максимальной толщины',color=ink,fontsize=16,weight='bold',pad=18)
ax.fill(*xy(blade.contour(1601)*1000).T,fc='#d7efeb',ec=teal,lw=2)
ax.plot(*np.array([A,K,B]).T,'--',color=ink,lw=1.6)
ax.plot([-1.9,8.5],[K[1]]*2,':',lw=1.7,color=rust)
ax.add_patch(Circle(C,1.15,ec=teal,fc='#a5dcd5',lw=2))
for pos,label,delta,col in [(A,'O₁',(.5,.2),ink),(B,'O₂',(.2,-.55),ink),(C,'C',(.1,.2),teal),(K,'K',(-.4,.25),rust)]:
    ax.scatter(*pos,s=23,color=col,zorder=6)
    ax.text(*(pos+delta),label,weight='bold',fontsize=13,color=col)
ax.annotate('',xy=C,xytext=K,arrowprops=dict(arrowstyle='<->',color=rust,lw=1.5))
ax.text(1.1,K[1]-.52,'3,41 мм',ha='center',color=rust,fontsize=11)
ax.text(6,-1.1,'β₁ = 78,46°     β₂ = 19,28°',color=ink,fontsize=13)
ax.text(6,-2,'Окружность Ø2,30 мм',color=teal,fontsize=14,weight='bold')
ax.text(6,-2.8,'K и C на глубине 4,987 мм',color=ink,fontsize=12)
fig.savefig(base/'construction.png',dpi=180,bbox_inches='tight',pad_inches=.22)
