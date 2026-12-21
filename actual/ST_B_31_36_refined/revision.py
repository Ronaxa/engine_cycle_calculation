from make_profiles import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
fig,axes=plt.subplots(1,3,figsize=(14,6))
fig.subplots_adjust(top=.8,bottom=.15,wspace=.18,left=.04,right=.98)
fig.text(.04,.91,'РК 36    /    Изменения контура',fontsize=20,weight='bold',color='#17354a')
prev=pd.read_csv(base/'previous/sections.csv')
new=pd.read_csv(base/'sections.csv')
mask=~prev.section.isin(['RK_0','RK_100'])
pd.testing.assert_frame_equal(prev[mask],new[mask])
for j,(ax,h,title,x,y) in enumerate(zip(axes,[0,100,100],['Втулка','Периферия','Периферия  ·  вход'],[(-6,4),(-1,15),(-.5,4.5)],[(-13,1),(-11,1),(-5.5,.5)])):
    ax.set(xlim=x,ylim=y,aspect='equal')
    ax.set_title(title,fontsize=14,color='#17354a',pad=12,weight='bold')
    ax.grid(color='#e0e8ec',lw=.6)
    ax.tick_params(length=0,colors='#537080')
    for sp in ax.spines.values(): sp.set_visible(False)
    for data,c,style,label in [(new,'#007873','-','После'),(prev,'#ce5825','--','До')]:
        p=data[data.section=='RK_'+str(h)][['x_mm','y_mm']].values
        if data is new: ax.fill(-p[:,1],-p[:,0],color=c,alpha=.09)
        ax.plot(-p[:,1],-p[:,0],style,color=c,lw=2 if data is new else 1.4,label=label)
        if j==0:
            m=maximum_inscribed_circle(Polygon(p),tolerance=.00001)
            C=-np.array(m.coords[0])[::-1]
            ax.add_patch(Circle(C,m.length,fill=False,color=c,ls=style,lw=1.6))
            ax.scatter(*C,color=c,s=22,zorder=4)
axes[0].legend(loc='upper left',bbox_to_anchor=(2.63,1.28),ncol=2,frameon=False,fontsize=13)
fig.text(.04,.04,'Размеры в мм. Входная фронтальная линия соответствует нулю по вертикали. Справа показан увеличенный фрагмент.',fontsize=11,color='#476176')
fig.savefig(base/'revision.png',dpi=180,bbox_inches='tight')
