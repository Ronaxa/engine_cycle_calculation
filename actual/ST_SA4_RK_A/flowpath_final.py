import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import Polygon
fig,ax=plt.subplots(figsize=(17.07,8.4))
fig.subplots_adjust(0,0,1,1)
ax.set(xlim=(-10,118),ylim=(-17,46),aspect='equal');ax.axis('off')
navy='#112f46'; grey='#51697d'; teal='#006e76'; blue='#2859a4';orange='#bb4b13'
def tx(x,y,s,size=13,c=navy,b=False,ha='center',rot=0):
 ax.text(x,y,s,ha=ha,va='center',fontsize=size,color=c,weight='bold' if b else 'normal',rotation=rot)
def line(x,y,c=navy,w=1,ls='-'): ax.plot(x,y,color=c,lw=w,ls=ls)
def arrow(x,y,X,Y,c=grey,style='<->'):
 ax.annotate('',(X,Y),(x,y),arrowprops=dict(arrowstyle=style,color=c,lw=1.1,shrinkA=0,shrinkB=0,mutation_scale=10))
def fmt(v):return ('%.2f'%v).rstrip('0').rstrip('.').replace('.',',')
from pathlib import Path
import json,io,contextlib
folder=Path(__file__).resolve().parent
nb=json.loads((folder.parent/'manual_final.ipynb').read_text())
env={}
with contextlib.redirect_stdout(io.StringIO()):
 for i in [1,17]:exec(''.join(nb['cells'][i]['source']),env)
gap=env['AXIAL_GAP_MM']
W=np.full(7,gap,dtype=float)
W[::2]=env['widths_mm']
x=np.r_[0,np.cumsum(W)]
h=np.repeat(np.r_[env['H_IN_MM'],env['heights']],[1,2,2,2,1])
g0=env['RADIAL_CLEARANCE']*1000
assert env['d']==105 and np.isclose(g0,.3)
assert np.allclose(h[1::2]-[0,g0,0,g0],env['blade'])
assert np.allclose(np.degrees(np.arctan(np.diff(h)[::2]/W[::2])),env['wall'])
assert np.isclose(x[-1],env['length_mm'])
print(x,h,env['wall'])
def channel(X,Y,k,sign,detail):
 def poly(xx,yy,fc,ec,w=1):
  ax.add_patch(Polygon(list(zip(X+k*np.array(xx),Y+sign*k*np.array(yy))),closed=True,facecolor=fc,edgecolor=ec,lw=w))
 poly([0,x[-1],x[-1],0],[0,0,-1.3,-1.3],'#d8e2e8','none')
 for j,i in enumerate([0,2,4,6]):
  l,r=x[i:i+2];u,v=h[i:i+2];g=g0*(j%2);cc=[teal,blue][j%2]
  poly([l,l,r,r],[0,u-g,v-g,0],['#cfefea','#d8e6fb'][j%2],cc,1.3 if detail else .7)
  if detail:
   mid=(l+r)/2
   tx(mid,10,'РК' if g else 'СА',17,cc,True)
   tx(mid,6.6,fmt(env['wall'][j])+'°',12,cc,True)
   if g:
    arrow(mid,(u+v)/2+4,mid,(u+v)/2-.15,orange,'->')
    tx(mid,(u+v)/2+5.25,'δ 0,3',12,orange,True)
   else:tx(mid,(u+v)/2+5.25,'h = '+fmt(v),12,teal,True)
   tx(mid,3.2,fmt(u-g)+' → '+fmt(v-g),10,cc,True)
   if j<3:arrow(r+1,8.6,r+6,8.6,grey,'->')
 poly(np.r_[x,x[::-1]],np.r_[h,h[::-1]+1.1],'#d8e2e8','none')
 line(X+k*x,Y+sign*k*h,navy,1.8 if detail else 1)
 line([X,X+k*x[-1]],[Y,Y],navy,1.8 if detail else 1)
tx(-7,42,'Проточная часть турбин',24,navy,True,'left')
tx(-7,37.9,'СТ   /   СА 31   ·   РК 36   ·   вариант А   /   60 605 об/мин   /   размеры в мм',13,grey,False,'left')
tx(114,41,'ПРОДОЛЬНЫЙ РАЗРЕЗ',12,teal,True,'right')
line([-7,114],[35.3]*2,'#cedae3')
channel(0,0,1,1,True)
for l,r,s in [(0,x[3],'Турбина компрессора'),(x[4],x[-1],'Силовая турбина')]:
 line([l,r],[28.5]*2,grey)
 tx((l+r)/2,30.7,s,14,navy,True)
for a in x:line([a,a],[-1.6,-5.7],'#9fb0bb',.8)
for l,r,w in zip(x,x[1:],W):
 arrow(l,-5,r,-5)
 tx((l+r)/2,-3.3,fmt(w),11,grey if w==7 else navy,w!=7)
for a,b,H in [(-2,0,16.5),(x[-1]+2,x[-1],h[-1])]:
 arrow(a,0,a,H)
 for y in (0,H):line([a,b],[y,y],grey,.8)
 tx(a+(-1.6 if a<0 else 1.6),H/2,fmt(H),13,navy,True,rot=90)
arrow(0,-8.7,x[-1],-8.7)
tx(x[-1]/2,-7.3,fmt(x[-1])+'  с учётом зазоров',12,navy,True)
tx(0,-12,'Под расчётным углом стенки указаны высоты пера на входе и выходе, мм.',11,grey,False,'left')
tx(0,-14.5,'СТ: максимальные осевые габариты. РК СТ: bₐ = '+' / '.join(map(fmt,env['rk_sheet'].ba))+' мм от втулки к периферии.',10,grey,False,'left')
line([81,81],[-14,32],'#cedae3')
tx(98.4,32.8,'Вид относительно оси',13,navy,True)
for sign in [1,-1]:channel(87.5,7.5+sign*52.5*.29,.29,sign,False)
line([83,114],[7.5,7.5],grey,1,'-.')
arrow(98.5,7.5-.29*52.5,98.5,7.5+.29*52.5)
tx(96.5,15.8,'Ø105',13,navy,True,rot=90)
tx(93.5,3.8,'ВТУЛКА',11,grey,True)
tx(98.5,-15.3,'Вход Ø138   ·   Выход Ø145,6',10,grey)
for ext in ['png','pdf']:fig.savefig(folder/('flowpath_final.'+ext),dpi=160)
