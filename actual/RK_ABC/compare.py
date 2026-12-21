from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
here=Path(__file__).resolve().parent
a=np.load(here/'shapes.npz')
df=pd.read_csv(here/'compare.csv')
old=pd.read_csv(here.parent/'ST_B_31_36_SA4'/'sections.csv')
ink='#132e47'; muted='#52697c'
colors=['#067668','#2c65ab','#a65124']
names=['А','Б','В']
def fmt(x,n=2):return f'{x:.{n}f}'.replace('.',',')
def label(x,y,t,size=12,c=ink,b=False,ha='left'):
 f.text(x,y,t,fontsize=size,ha=ha,va='center',color=c,weight='bold' if b else 'normal')
def lin(y):
 f.add_artist(Line2D([.035,.965],[y,y],color='#cddbe3',lw=.8,transform=f.transFigure))
f=plt.figure(figsize=(14,11))
label(.035,.955,'Рабочее колесо  /  Три варианта хорды',23,b=True)
label(.035,.915,'Один масштаб во всех ячейках. Совмещены центры входных кромок. Размеры в миллиметрах.',12,muted)
label(.035,.87,'Сечение',12,muted,True)
for j,z in enumerate([36,38,40]):
 label(.286+j*.27,.87,f'{names[j]}    /    {z} лопаток' if j!=2 else 'В    /    40 лопаток',15,colors[j],True,'center')
for h,H in enumerate([0,50,100]):
 y=.844-.256*h
 lin(y)
 label(.035,y-.11,['Втулка','Середина','Периферия'][h],14,b=True)
 label(.035,y-.142,str(H)+' % пера',11,muted)
 orig=old[old.section==f'RK_{H}'][['x_mm','y_mm']].values
 for j,z in enumerate([36,38,40]):
  c=colors[j];x=.286+j*.27
  ax=f.add_axes([x-.132,y-.213,.264,.202])
  key=f'Z{z}_{H}';q=a[key];ch=a[key+'ch']
  r=df[(df.Z==z)&(df['h%']==H)].iloc[0]
  dx=[-2,-4,-5.7][h]
  ax.fill(q[:,1],-q[:,0],fc=c+'22',ec=c,lw=1.7)
  ax.plot(orig[:,1],-orig[:,0],color='#7d8c99',lw=1.2,ls=(0,(4,3)))
  ax.plot(ch[:,1],-ch[:,0],color=c,lw=.85,marker='o',ms=3)
  ax.add_patch(Circle((r.Y_Dmax,-r.X_Dmax),r.Dmax/2,fill=False,color=c,lw=.8))
  ax.set(xlim=(dx-11,dx+11),ylim=(-16.3,1.05),aspect='equal');ax.axis('off')
  label(x,y-.232,f'b = {fmt(r.b)}     bₐ = {fmt(r.ba)}     γ = {fmt(r.γ)}°',11,ink,False,'center')
lin(.076)
label(.035,.038,'Пунктир — исходный Лист 1     •     Прямая — хорда b     •     Окружность — максимальная толщина     •     γ — угол хорды к фронту решётки',11,muted)
f.savefig(here/'profiles.png',dpi=150)
plt.close(f)
for j,z in enumerate([36,38,40]):
 c=colors[j]
 f=plt.figure(figsize=(14,7.3))
 label(.035,.935,f'{names[j]}    /    Рабочее колесо    •    Z = {z}',21,c,True)
 label(.035,.874,'Выходной шаг решётки. Красный отрезок соединяет точки минимального зазора. Размеры в миллиметрах.',12,muted)
 lin(.835)
 for h,H in enumerate([0,50,100]):
  x=.19+.31*h; key=f'Z{z}_{H}'
  q=a[key];gap=a[key+'gap']
  r=df[(df.Z==z)&(df['h%']==H)].iloc[0]
  label(x,.785,['Втулка','Среднее сечение','Периферия'][h],15,ink,True,'center')
  ax=f.add_axes([x-.15,.36,.30,.39])
  for shift in [0,r.t]:
   ax.fill(q[:,1]+shift,-q[:,0],fc=c+'1c',ec=c,lw=1.5)
   ax.add_patch(Circle((r.Y_Dmax+shift,-r.X_Dmax),r.Dmax/2,fill=False,color=c,lw=.75))
  ax.plot(gap[:,1],-gap[:,0],color='#d14135',lw=2,marker='o',ms=4)
  mid=(q[:,1].min()+q[:,1].max()+r.t)/2
  ax.set(xlim=(mid-13.5,mid+13.5),ylim=(-16.5,1.5),aspect='equal');ax.axis('off')
  for k,t in enumerate([f'Горло {fmt(r.горло,3)}    /    шаг {fmt(r.t,3)}',f'b/t = {fmt(r["b/t"],3)}     •     F = {fmt(r.F)} мм²',f'β₁л = {fmt(r.β1л)}°     •     β₂л = {fmt(r.β2л)}°',f'Затылочный угол {fmt(r.затылок)}°',f'Расширение канала {fmt(r["рост%"])} %']):
   label(x,.325-k*.048,t,12,c if k==0 else ink,k==0,'center')
 lin(.088)
 label(.035,.047,'Углы потока β₂ от корня к периферии     31,06°   /   24,88°   /   19,28°        •        β₁л и β₂л измерены по металлу',11,muted)
 f.savefig(here/f'channels_{z}.png',dpi=150);plt.close(f)
