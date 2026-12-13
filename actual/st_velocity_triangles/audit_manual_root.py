"""Audit the right-hand rotor root copied from the live KOMPAS view."""
from pathlib import Path
import json
import numpy as np
from sheet_1 import sample_curve,prepare_sheet,plt
from shapely.geometry import Polygon,Point,LineString
from shapely.ops import nearest_points
from shapely.affinity import translate
from shapely import maximum_inscribed_circle

base=Path(__file__).resolve().parent
out=base.parents[1]/'output'/'sheet_1'
cad=json.loads((base/'root_manual_cad.json').read_text(encoding='utf8'))
data=json.loads((out/'variant.json').read_text(encoding='utf8'))
root=data['sections'][3]
pitch=root['row']['pitch_mm']
origin=np.array(cad['edges'][2][:2])+[0,.5]
def local(x):return (origin-np.asarray(x))[...,::-1]
def arc(e):
 x,y,r,end,start=e
 return dict(type='arc',center_mm=local([x,y]).tolist(),radius_mm=r,start_rad=np.radians(-90-start),end_rad=np.radians(-90-start-(end-start)%360))
walls=[dict(type='bezier',points_mm=local(w).tolist()) for w in cad['walls']]
arcs=list(map(arc,cad['edges']))
curves=walls[:2]+arcs[:2]+walls[2:]+arcs[2:]
def points(cs):return [sample_curve(c,np.linspace(0,1,4001)) for c in cs]
def poly(cs):return Polygon(np.vstack([w[:-1] for w in points(cs)]))
for i in [0,1,4]:
 for j,k in [(0,i-1),(-1,i+1)]:
  if curves[k]["type"]=="arc":
   pt=points([curves[k]])[0][-1 if j==0 else 0]
   assert np.linalg.norm(pt-curves[i]["points_mm"][j])<1e-6
   curves[i]["points_mm"][j]=pt.tolist()
old=poly(root['curves'])
parts=points(curves)
shape=poly(curves)
assert shape.is_valid
neighbor=translate(shape,yoff=pitch)
assert shape.disjoint(neighbor)
gap=shape.distance(neighbor)
mic=maximum_inscribed_circle(shape,tolerance=1e-6)
center=Point(local(cad['circle'][:2]))
radius=cad['circle'][2]
print('circle',center,radius*2,[center.distance(LineString(w))-radius for w in (np.vstack(parts[:2]),parts[4])])
def angle(a,b):return np.degrees(np.arccos(np.clip(a@b/np.linalg.norm(a)/np.linalg.norm(b),-1,1)))
def tangent(c,end):
 if 'points_mm' in c:return np.diff(c['points_mm'],axis=0)[-1 if end else 0]
 t=c['end_rad' if end else 'start_rad']
 return np.array([np.sin(t),-np.cos(t)])
for i,c in enumerate(curves):
 print(i,np.linalg.norm(parts[i-1][-1]-parts[i][0]),angle(tangent(curves[i-1],True),tangent(c,False)))
for c in walls:
 p=np.array(c['points_mm'])
 def der(p):return sample_curve(dict(type='bezier',points_mm=p),np.linspace(0,1,10001))
 v=der(np.diff(p,axis=0));w=der(np.diff(p,n=2,axis=0))
 k=v[:,0]*w[:,1]-v[:,1]*w[:,0]
 print('inflections',np.where(np.diff(np.sign(k)))[0]/10000)
root.pop('circle_contacts_mm',None)
root['curves']=curves
root['row'].update(display_circle_center_mm=list(mic.coords[0]),display_circle_diameter_mm=2*mic.length,method='Ручное корневое сечение',measured_gap_mm=gap)
_,ss,_,_,_=prepare_sheet(data)
row=ss[3]['row']
print(row)
print('mic',mic.coords[0],'overlap',np.ptp(np.array(shape.exterior.coords)[:,1])-pitch,'mixed',shape.distance(translate(old,yoff=pitch)))

def metal(cs):
 def direction(v):return v/np.linalg.norm(v)
 ent=direction(tangent(cs[0],False))-direction(tangent(cs[4],True))
 ext=direction(tangent(cs[1],True))-direction(tangent(cs[4],False))
 return angle(ent,[0,1]),angle(ext,[0,-1])
print('metal',metal(curves))
print('centroid',shape.centroid,'gap endpoints',nearest_points(shape,neighbor))
root['row'].update({k:v for k,v in row.items() if k!='mean_line_break'})
root['row'].pop('mean_line_break',None)
(out/'manual_root_variant.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
fig,axes=plt.subplots(1,2,figsize=(10,6),layout='constrained')
def xy(obj):return -np.array(obj.coords)[:,::-1].T
for ax in axes:
 ax.set_aspect('equal')
 ax.axis('off')
 ax.plot(*xy(shape.exterior),color='#17314e',lw=2)
axes[0].plot(*xy(old.exterior),color='#87949f',ls='--',label='Исходный профиль')
axes[0].add_patch(plt.Circle(xy(center).ravel(),radius,fill=False,color='#3070bf',label='Окружность из КОМПАС'))
for j,off in [(0,(-42,6)),(5,(20,0)),(2,(-65,0))]:
 pt=-parts[j][0,::-1]
 axes[0].scatter(*pt,color='#ae401b',s=22,zorder=4)
 axes[0].annotate(f'{angle(tangent(curves[j-1],True),tangent(curves[j],False)):.2f}°'.replace('.',','),pt,xytext=off,textcoords='offset points',color='#ae401b')
axes[0].legend(loc='lower center',bbox_to_anchor=(.5,-.17),frameon=False)
axes[0].set_title('Разрывы касательной у кромок')
axes[1].plot(*xy(neighbor.exterior),color='#17314e',lw=2)
axes[1].plot(*xy(LineString(nearest_points(shape,neighbor))),color='#138a6b',lw=3)
axes[1].set_title('Две копии правой лопатки')
axes[1].text(.5,-.08,'Шаг 6,780 мм    ·    Горло 3,413 мм',ha='center',transform=axes[1].transAxes)
fig.savefig(out/'manual_root.png',dpi=150,bbox_inches='tight')
