from probe import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from shapely.ops import nearest_points
source=json.loads((HERE/'parameters.json').read_text(encoding='utf8'))
p=source['sections'][1];g=build(p);z=g['contour'](3000)
poly=Polygon(np.column_stack([-z[:,1],-z[:,0]]))
assert poly.is_valid
fig,ax=plt.subplots(figsize=(11,7))
for off in [0,p['pitch']]:
 ax.fill(-z[:,1]+off,-z[:,0],color='#e5f0f7')
 ax.plot(-z[:,1]+off,-z[:,0],color='#17649a',lw=2)
 cx,cy=p['thickness_center_mm']
 ax.add_patch(plt.Circle((-cy+off,-cx),p['maximum_thickness_mm']/2,fill=False,color='#188b70',lw=1.2))
 ax.plot(-cy+off,-cx,'+',color='#188b70',ms=6)
a,b=nearest_points(poly,translate(poly,xoff=p['pitch']))
ax.plot([a.x,b.x],[a.y,b.y],ls='--',color='#c66523',lw=1.2)
ax.text((a.x+b.x)/2+.2,(a.y+b.y)/2,f"Горло {p['throat_mm']:.3f} мм",color='#9b4b17',fontsize=10)
ax.annotate('',xy=(0,1),xytext=(p['pitch'],1),arrowprops=dict(arrowstyle='<->'))
ax.text(p['pitch']/2,1.3,f"Шаг t = {p['pitch']:.3f} мм",ha='center',fontsize=11)
ax.set_aspect('equal');ax.set_xlim(-2,19);ax.set_ylim(-9.5,2)
ax.set_xlabel('Окружная координата, мм');ax.set_ylabel('Осевая координата, мм');ax.grid(alpha=.2)
ax.set_title('РК силовой турбины • среднее сечение',fontsize=17,pad=20)
fig.text(.5,.085,f"bₐ = {p['ba']:.3f} мм; b = {p['chord_mm']:.3f} мм; γ = {p['stagger_deg']:.2f}°; Dmax = {p['maximum_thickness_mm']:.3f} мм",ha='center',fontsize=11)
fig.text(.5,.05,f"β₁ = {p['b1']:.4f}°; β₂ = {p['b2']:.4f}°; кромки Ø{2*p['r1']:.3f} / Ø{2*p['r2']:.3f} мм",ha='center',fontsize=11)
fig.text(.5,.015,'Исходный вариант по учебнику. Поправки на угол атаки и отставание пока приняты нулевыми.',ha='center',fontsize=9,color='#98401f')
fig.tight_layout(rect=(0,.13,1,1))
fig.savefig(HERE/'RK_middle.png',dpi=180,bbox_inches='tight',pad_inches=.2)
fig.savefig(HERE/'RK_middle.svg',bbox_inches='tight',pad_inches=.2)
