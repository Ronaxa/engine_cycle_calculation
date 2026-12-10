from probe import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=HERE.parent/'six_sections_current';out.mkdir(exist_ok=True)
previous=json.loads((HERE.parent/'six_sections_full_tail/sections.json').read_text(encoding='utf8'))
params=json.loads((HERE/'parameters.json').read_text(encoding='utf8'))['sections']
geo=json.loads((HERE/'geometry.json').read_text(encoding='utf8'))
middle=json.loads((HERE/'middle_thicker/parameters.json').read_text(encoding='utf8'))
geo[1]=json.loads((HERE/'middle_thicker/geometry.json').read_text(encoding='utf8'))
sections=previous[:3]
for i,(p,g) in enumerate(zip(params,geo)):
 def bezier(points):return dict(type='bezier',points_mm=points)
 def arc(center,r,angles):return dict(type='arc',center_mm=center,radius_mm=r,start_rad=angles[0],end_rad=angles[1])
 curves=[bezier(g['suction_bezier_mm']),arc(g['trailing_center_mm'],g['trailing_radius_mm'],g['trailing_arc_rad']),bezier(g['pressure_bezier_mm'][::-1]),arc(g['leading_center_mm'],g['leading_radius_mm'],g['leading_arc_rad'])]
 row=dict(row='РК',section=p['name'],ba_mm=p['ba'],chord_mm=p['chord_mm'],gamma_deg=p['stagger_deg'],pitch_mm=p['pitch'],diameter_le_mm=2*p['r1'],diameter_te_mm=2*p['r2'],max_thickness_mm=p['maximum_thickness_mm'],max_circle_center_mm=p['thickness_center_mm'],status='textbook_baseline',beta1=p['b1'],beta2=p['b2'])
 if i==0:row['status']='user_approved_original_root'
 if i==1:row.update(max_thickness_mm=middle['diameter_after_mm'],max_circle_center_mm=middle['center_after_mm'],status='middle_thickened_1p4')
 sections.append(dict(row=row,curves=curves))
def sample(c,n=1500):
 t=np.linspace(0,1,n)
 if c['type']=='bezier':return evaluate(np.array(c['points_mm']),t)
 a=c['start_rad']+t*(c['end_rad']-c['start_rad']);return np.array(c['center_mm'])+c['radius_mm']*np.column_stack([np.cos(a),np.sin(a)])
fig,axs=plt.subplots(2,3,figsize=(16,11));fig.subplots_adjust(left=.025,right=.975,top=.88,bottom=.15,wspace=.10,hspace=.50)
fig.suptitle('Силовая турбина • все шесть сечений СА и РК',fontsize=20,y=.975)
fig.text(.5,.925,'РК: утверждённый корень, среднее Ø1,40 мм, периферия по учебнику. СА — прежние эскизы.',ha='center',fontsize=12)
for i,(ax,item) in enumerate(zip(axs.flat,sections)):
 row=item['row'];curves=item['curves'];z=np.concatenate([sample(c) for c in curves]);poly=Polygon(z)
 assert poly.is_valid
 gap=poly.distance(translate(poly,yoff=row['pitch_mm']));assert gap>0
 row['measured_gap_mm']=gap;sign=1 if i<3 else -1
 ax.fill(sign*z[:,1],-z[:,0],color='#e5f0f7')
 for c in curves:
  a=sample(c,800);ax.plot(sign*a[:,1],-a[:,0],color='#17649a',lw=1.8)
 center=row['max_circle_center_mm'];ax.add_patch(plt.Circle((sign*center[1],-center[0]),row['max_thickness_mm']/2,fill=False,color='#188b70',lw=1.1))
 ax.set_aspect('equal');ax.set_xlim(-13,13);ax.set_ylim(-17,2);ax.axis('off');ax.set_title(f"{'СА' if i<3 else 'РК'} — {row['section']}",fontsize=14)
 ax.text(.5,-.02,f"bₐ = {row['ba_mm']:.3f} мм; b = {row['chord_mm']:.3f} мм; γ = {row['gamma_deg']:.2f}°\nDmax = {row['max_thickness_mm']:.3f} мм; кромки Ø{row['diameter_le_mm']:.3f} / Ø{row['diameter_te_mm']:.3f} мм\nШаг = {row['pitch_mm']:.3f} мм; горло = {gap:.3f} мм",transform=ax.transAxes,ha='center',va='top',fontsize=10,linespacing=1.6)
fig.text(.025,.055,'Все профили показаны в одном масштабе. Треугольники РК сохранены; корень — без смещения окружности.',fontsize=11)
fig.text(.025,.025,'РК: первый расчётный эскиз с нулевыми поправками к углам. СА ещё не перестроен по новой методике.',fontsize=11,color='#98401f')
fig.savefig(out/'six_sections.png',dpi=180,bbox_inches='tight',pad_inches=.2)
fig.savefig(out/'six_sections.svg',bbox_inches='tight',pad_inches=.2)
(out/'sections.json').write_text(json.dumps(sections,ensure_ascii=False,indent=2),encoding='utf8')
print(out.resolve())
