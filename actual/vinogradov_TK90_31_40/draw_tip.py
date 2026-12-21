from export_blades_cdw import profile,base
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Circle
from modules.dxf.unit import unit_thickness_circle
import ezdxf
p=profile(9)
s=p['vinogradov_section']
b=s.blade
K=b.metadata['K_mm']
C,r=unit_thickness_circle(p)
le,te=[edge.center*1000 for edge in (b.leading_edge,b.trailing_edge)]
P=b.pressure.segments[1].evaluate(1)*1000
S=2*C-P
def xy(v):
    return np.array(v)[...,::-1]*[1,-1]
pts=b.contour(1601)*1000
fig,ax=plt.subplots(figsize=(11,7))
fig.subplots_adjust(left=.02,right=.98,top=.88,bottom=.06)
ax.set(xlim=(-12.3,4),ylim=(-10.4,.8),aspect='equal')
ax.axis('off')
blue='#215785';green='#05786f';red='#bd481d';ink='#14344b'
ax.fill(*xy(pts).T,color='#c4e7df',ec=green,lw=2)
def line(a,b,col,style='-',lw=1.4):
    ax.plot(*xy([a,b]).T,style,color=col,lw=lw)
def label(x,y,t,col=ink,size=13):
    ax.text(x,y,t,ha='center',va='center',fontsize=size,weight='bold',color=col)
for e in [le,te]:line(e,K,blue,'--')
line([K[0],-11.8],[K[0],3.2],red,'--')
ax.add_patch(Circle(xy(C),r,facecolor='#fff',edgecolor=green,lw=2))
line(S,P,green)
line(K,C,red)
ax.scatter(*xy([S,P]).T,s=30,c=green,zorder=6)
ax.scatter(*xy([K,C]).T,s=38,c=red,zorder=7)
ax.scatter(*xy([le,te]).T,s=17,c=blue,zorder=7)
label(.85,-5.55,'K',red)
label(-2.2,-6.32,'O',red)
label(-2.9,-1.7,'β₁ = 78,21°',blue)
label(-6.3,-9.6,'β₂ = 16,23°',blue)
label(-8.1,-5.52,'Горизонталь через K',red)
label(-7.3,-3.06,'Ø 2,053 мм',green,16)
line([3.35,-6.5],[5.27,-2.82],green)
ax.annotate('',xy=(-2.024,-4.06),xytext=(.536,-4.06),arrowprops=dict(arrowstyle='<->',color=red,lw=1.5))
for m in [C,K]:line(m,[3.93,m[1]],red,':',1)
label(-.74,-3.69,'2,560 мм',red)
fig.text(.06,.917,'РК    /    Периферия    •    Новое положение максимальной толщины',color=ink,weight='bold',size=17)
fig.savefig(base/'RK_tip_K.png',dpi=180)
doc=ezdxf.new('R2010'); doc.units=4
m=doc.modelspace()
for name,color in [('RK',7),('BETA',5),('DMAX',3),('K',1)]:doc.layers.add(name,color=color)
for e in (le,te):m.add_line(xy(e),xy(K),dxfattribs={'layer':'BETA'})
m.add_line(xy([K[0],-11.8]),xy([K[0],3.2]),dxfattribs={'layer':'K'})
m.add_line(xy(P),xy(S),dxfattribs={'layer':'DMAX'})
m.add_circle(xy(C),r,dxfattribs={'layer':'DMAX'})
for center in (K,C):m.add_point(xy(center),dxfattribs={'layer':'K'})
for e in [b.leading_edge,b.trailing_edge,*b.pressure.segments]:
    v=np.degrees([e.start_angle,e.end_angle])-90
    m.add_arc(xy(e.center*1000),e.radius*1000,min(v),max(v),dxfattribs={'layer':'RK'})
m.add_open_spline(np.column_stack([xy(b.suction.segments[0].control_points*1000),np.zeros(3)]),degree=2,dxfattribs={'layer':'RK'})
doc.set_modelspace_vport(height=14,center=(-4,-5))
doc.saveas(base/'RK_tip_K.dxf')
assert not ezdxf.readfile(base/'RK_tip_K.dxf').audit().errors
