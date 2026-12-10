from probe import *
from scipy.optimize import brentq
import hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from shapely.ops import nearest_points
NB=HERE.parent/'turbine_manual_calculator.ipynb'
digest=hashlib.sha256(NB.read_bytes()).hexdigest()
results=[];geometries=[]
for i,original in enumerate(inputs):
 p=dict(original,g2=2. if i==0 else 5.)
 if i==0:p.update(g1=35.,split1=1/3)
 target=p['pitch']*np.sin(np.deg2rad(p['b2']))
 def error(q):
  g=build(dict(p,M_fraction=q));poly=Polygon(g['contour'](800))
  if not poly.is_valid:raise ValueError('Invalid contour')
  return poly.distance(translate(poly,yoff=p['pitch']))-target
 qs=np.linspace(.35,.8,91);es=[error(q) for q in qs]
 intervals=[(qs[j],qs[j+1]) for j in range(len(qs)-1) if es[j]*es[j+1]<=0]
 if not intervals:raise ValueError((p['name'],min(es),max(es)))
 lo,hi=min(intervals,key=lambda ab:abs(np.mean(ab)-.5))
 p['M_fraction']=brentq(error,lo,hi,xtol=1e-11)
 g=build(p);poly=Polygon(g['contour'](4000));assert poly.is_valid
 gap=poly.distance(translate(poly,yoff=p['pitch']))
 assert abs(gap-target)<.0001
 mic=maximum_inscribed_circle(poly,tolerance=1e-6)
 b=np.linalg.norm(g['A']);gamma=np.degrees(np.arctan2(p['ba'],-g['A'][1]))
 # Verify prescribed endpoint tangents of both parabolas.
 actual=[np.degrees(np.arctan2(*(c[1]-c[0])[::-1])) for c in [g['s'],g['pr']]]
 expected=[90-p['b1']+p['g1']*(1-p['split1']),90-p['b1']-p['g1']*p['split1']]
 np.testing.assert_allclose(actual,expected,atol=1e-10)
 actual_out=[np.degrees(np.arctan2(*(c[-1]-c[-2])[::-1])) for c in [g['s'],g['pr']]]
 expected_out=[p['b2']-90-p['g2']*(1-p['split2']),p['b2']-90+p['g2']*p['split2']]
 np.testing.assert_allclose(actual_out,expected_out,atol=1e-10)
 r=dict(**p,chord_mm=b,stagger_deg=gamma,area_mm2=poly.area,maximum_thickness_mm=2*mic.length,thickness_center_mm=list(mic.coords[0]),throat_mm=gap,target_throat_mm=target,beta2_grid_deg=float(np.degrees(np.arcsin(gap/p['pitch']))),relative_pitch=p['pitch']/b)
 results.append(r);geometries.append(g)
 print(p['name'],'M',p['M_fraction'],'b',b,'area',poly.area,'Dmax',2*mic.length,'gap',gap,'t/b',p['pitch']/b,flush=True)
assert np.all(np.diff([r['chord_mm'] for r in results])<0), 'Chord taper not preserved'
assert np.all(np.diff([r['area_mm2'] for r in results])<0), 'Area taper not preserved'
(HERE/'parameters.json').write_text(json.dumps(dict(source_notebook_sha256=digest,source='1.pdf pp.79-84, figs.28-30',assumptions=['i=0 and deviation=0; beta_metal=beta_flow is preliminary','gamma1 approximated within graph fig.29, not an exact empirical law','46 rotor blades from current notebook; widths from approved width candidate','Side contours are quadratic parabolas represented as degree-elevated cubic Beziers','M moved to match geometric throat; local passage diffusion not fully assessed'],sections=results),ensure_ascii=False,indent=2),encoding='utf8')
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42})
fig,axs=plt.subplots(2,3,figsize=(17,11),gridspec_kw={'height_ratios':[2.2,1]})
fig.subplots_adjust(left=.045,right=.985,top=.88,bottom=.15,hspace=.5,wspace=.3)
fig.suptitle('РК силовой турбины • построение по учебнику',fontsize=20,y=.98)
fig.text(.5,.94,'Рис. 28–30, стр. 79–84 • 46 лопаток • треугольники из сохранённого расчёта, без изменений',ha='center',fontsize=12)
for i,(p,g) in enumerate(zip(results,geometries)):
 ax=axs[0,i];z=g['contour'](1500);xy=np.column_stack([-z[:,1],-z[:,0]])
 for off in [0,p['pitch']]:
  ax.fill(xy[:,0]+off,xy[:,1],color='#e5f0f7');ax.plot(xy[:,0]+off,xy[:,1],color='#17649a',lw=1.5)
 E=np.array([0.,0.]);M=g['M'];A=g['A'];skeleton=np.array([E,M,A])
 ax.plot(-skeleton[:,1],-skeleton[:,0],ls='--',color='#777777',lw=.8)
 for name,pt in [('E',E),('M',M),('A',A)]:ax.text(-pt[1]-.3,-pt[0]+.3,name,fontsize=9)
 # Circumferential pitch marked between matching inlet extrema.
 ax.annotate('',xy=(0,1.3),xytext=(p['pitch'],1.3),arrowprops=dict(arrowstyle='<->',lw=.8))
 ax.text(p['pitch']/2,1.65,f"t = {p['pitch']:.3f} мм",ha='center',fontsize=9)
 poly=Polygon(xy);other=translate(poly,xoff=p['pitch']);a,b=nearest_points(poly,other)
 ax.plot([a.x,b.x],[a.y,b.y],ls='--',color='#c16f28',lw=1)
 ax.text((a.x+b.x)/2,(a.y+b.y)/2+.4,f"a = {p['throat_mm']:.3f}",ha='center',fontsize=8,color='#9b4b17')
 # A small family of circles inscribed in the passage (fig.30).
 from shapely.geometry import LineString,Point
 from scipy.optimize import minimize_scalar
 channel_circles=[]
 for y in np.linspace(-1.5,-p['ba']+.9,6):
  l=poly.intersection(LineString([(-30,y),(35,y)]));rr=other.intersection(LineString([(-30,y),(35,y)]))
  if l.is_empty or rr.is_empty:continue
  lo=l.bounds[2];hi=rr.bounds[0]
  if hi<=lo:continue
  def radius(x):return min(Point(x,y).distance(poly),Point(x,y).distance(other))
  opt=minimize_scalar(lambda x:-radius(x),bounds=(lo,hi),method='bounded')
  r=radius(opt.x)
  ax.add_patch(plt.Circle((opt.x,y),r,fill=False,color='#888888',lw=.65,alpha=.7))
  channel_circles.append([float(opt.x),float(y),float(2*r)])
 p['passage_circles_xy_d_mm']=channel_circles
 ax.set_aspect('equal');ax.set_xlim(-6,23);ax.set_ylim(-14,3);ax.axis('off');ax.set_title(p['name'],fontsize=14)
 ax.text(.5,-.05,f"bₐ = {p['ba']:.3f}; b = {p['chord_mm']:.3f} мм; γ = {p['stagger_deg']:.2f}°\nβ₁л = {p['b1']:.2f}°; β₂л = {p['b2']:.2f}°\nγ₁ = {p['g1']:.2f}°; γ₂ = {p['g2']:.2f}°; t/b = {p['relative_pitch']:.3f}",ha='center',va='top',transform=ax.transAxes,fontsize=9,linespacing=1.5)
 ax=axs[1,i];f=p['flow'];O=np.array([0.,0.])
 c1=np.array([-f['c1u'],-f['c1a']]);w1=np.array([-(f['c1u']-f['u1']),-f['c1a']]);c2=np.array([f['c2u'],-f['c2a']]);w2=np.array([f['c2u']+f['u2'],-f['c2a']])
 for start,end,label,col in [(O,c1,'c₁','#17649a'),(O,w1,'w₁','#c66523'),(w1,c1,'u₁','#222222'),(O,c2,'c₂','#188b70'),(O,w2,'w₂','#b35c28'),(w2,c2,'u₂','#555555')]:
  ax.annotate('',xy=end,xytext=start,arrowprops=dict(arrowstyle='->',color=col,lw=1));mid=(start+end)/2;ax.text(mid[0],mid[1]+12,label,color=col,fontsize=9)
 ax.axhline(0,color='.6',lw=.5);ax.set_aspect('equal');ax.set_xlim(-520,560);ax.set_ylim(-285,40);ax.axis('off')
 ax.set_title(f"β₁ = {f['beta1']:.4f}°; β₂ = {f['beta2']:.4f}°",fontsize=11)
fig.text(.035,.075,'Кромки: r₁ = 0,035 bₐ; выходная толщина 0,5 мм (стр. 80). Серые окружности — проверка межлопаточного канала.',fontsize=11)
fig.text(.035,.04,'Первое приближение: углы атаки и отставания приняты нулевыми. Геометрическое горло согласовано; аэродинамика не подтверждена.',fontsize=10,color='#98401f')
fig.savefig(HERE/'RK_textbook_sections.png',dpi=180,bbox_inches='tight',pad_inches=.2)
fig.savefig(HERE/'RK_textbook_sections.pdf',bbox_inches='tight',pad_inches=.2)
fig.savefig(HERE/'RK_textbook_sections.svg',bbox_inches='tight',pad_inches=.2)
# Persist the actual constructions, including passage circles used on the sheet.
saved=json.loads((HERE/'parameters.json').read_text(encoding='utf8'));saved['sections']=results
(HERE/'parameters.json').write_text(json.dumps(saved,ensure_ascii=False,indent=2),encoding='utf8')
geometry=[]
for p,g in zip(results,geometries):
 geometry.append(dict(section=p['name'],pressure_bezier_mm=g['pr'].tolist(),suction_bezier_mm=g['s'].tolist(),leading_center_mm=g['C1'].tolist(),trailing_center_mm=g['C2'].tolist(),leading_radius_mm=p['r1'],trailing_radius_mm=p['r2'],leading_arc_rad=g['le_angles'],trailing_arc_rad=g['te_angles'],E_mm=[0,0],M_mm=g['M'].tolist(),A_mm=g['A'].tolist()))
(HERE/'geometry.json').write_text(json.dumps(geometry,ensure_ascii=False,indent=2),encoding='utf8')
for name in ['codex_turbine_ezdxf','codex_turbine_ezdxf_deps']:sys.path.insert(0,str(Path(os.environ['TEMP'])/name))
import ezdxf
from ezdxf import zoom
doc=ezdxf.new('R2010',units=4);ms=doc.modelspace()
for name,color in [('PROFILE',7),('NEIGHBOR',8),('PASSAGE_CIRCLES',9),('CONSTRUCTION',4),('LABELS',7)]:doc.layers.new(name,dxfattribs={'color':color})
def transform(z,off):
 z=np.asarray(z);return np.stack([-z[...,1],-z[...,0]],axis=-1)+off
for i,(p,g) in enumerate(zip(results,geometries)):
 off=np.array([i*35.,0.])
 for shift,layer in [(0,'PROFILE'),(p['pitch'],'NEIGHBOR')]:
  offset=off+[shift,0]
  for cp in [g['s'],g['pr']]:
   z=transform(cp,offset);ms.add_open_spline(np.column_stack([z,np.zeros(len(z))]),degree=3,dxfattribs={'layer':layer})
  for center,radius,angles in [(g['C1'],p['r1'],g['le_angles']),(g['C2'],p['r2'],g['te_angles'])]:
   ctr=transform(center,offset);ends=np.array(angles)
   points=transform(center+radius*np.column_stack([np.cos(ends),np.sin(ends)]),offset)-ctr
   aa=np.degrees(np.arctan2(points[:,1],points[:,0]))
   # Reflection x=-circ, y=-axial reverses the clockwise source arcs.
   ms.add_arc(ctr,radius,aa[0],aa[1],dxfattribs={'layer':layer})
  ms.add_lwpolyline(transform(np.array([[0.,0.],g['M'],g['A']]),offset),dxfattribs={'layer':'CONSTRUCTION'})
 for x,y,d in p['passage_circles_xy_d_mm']:ms.add_circle(off+[x,y],d/2,dxfattribs={'layer':'PASSAGE_CIRCLES'})
 ms.add_text(f"RK {p['name']} ba={p['ba']:.3f}; t={p['pitch']:.3f}; Z=46",dxfattribs={'height':.8,'layer':'LABELS'}).set_placement(off+[-4,3])
zoom.extents(ms);doc.saveas(HERE/'RK_textbook_all_three.dxf')
rr=ezdxf.readfile(HERE/'RK_textbook_all_three.dxf');assert not rr.audit().errors
spl=list(rr.modelspace().query('SPLINE[layer=="PROFILE"]'));j=0
for i,g in enumerate(geometries):
 for cp in [g['s'],g['pr']]:
  t=np.linspace(0,1,25);actual=np.array(list(spl[j].construction_tool().points(t)))[:,:2]
  np.testing.assert_allclose(actual,transform(evaluate(cp,t),[35*i,0]),atol=1e-9);j+=1
notes='''Построение РК по учебнику 1.pdf, глава 8, стр.79–84, рис.28–30.
Источник треугольников: сохранённая таблица ячейки 62 pi_k = 5/turbine_manual_calculator.ipynb. Расчёт и файл не изменены.
Число лопаток 46 взято из RPZ_COUNTS актуального ноутбука; число СА 47 взаимно просто с 46. Старое эскизное число 36 не используется.
Осевые ширины 11,4 / 8,47204016 / 6,4 мм сохранены из согласованного blade_width_candidate.json.
Для первого приближения i=0, delta=0: beta1л=beta1, beta2л=beta2. Это явное проектное допущение, а не вычисленные поправки.
Радиусы входа 0,035 ba, выходная толщина 0,5 мм — выбор в пределах рекомендаций стр.80; уменьшенные при масштабировании прежние выходные кромки не используются.
gamma1: график рис.29 прочитан приближённо (35 / 21,315 / 13,323 град). gamma1к/gamma1=1/3 у корня и 0,2 в остальных сечениях. gamma2=2/5/5 град, gamma2к/gamma2=0,2. Это допустимые проектные выборы по стр.81–82.
Средняя линия задаётся направлениями EM и MA. M первоначально на половине ba; далее перемещена для согласования горла по стр.84. Итоговые координаты сохранены в geometry.json.
Обводы — две квадратичные параболы, касательные к окружностям кромок; в DXF они точно представлены повышением степени до кубической Безье. Метод Wang и его коэффициенты не используются.
Проверены замкнутость, отсутствие самопересечений, направления касательных, отсутствие пересечения соседних профилей и arcsin(a/t)=beta2 при одинаковых высотах входа/выхода РК.
Хорда и площадь уменьшаются к периферии. Корневой t/b=0,608 находится в приведённом на стр.83 диапазоне 0,55–0,65; средний 0,743 — в обычном диапазоне; периферийный 0,874 немного превышает ориентир 0,85 (стр.82).
Серые окружности находятся в МЕЖЛОПАТОЧНОМ КАНАЛЕ. Они не являются окружностями толщины металла. Полная проверка приведённого канала по рис.30, потерь, поправок на отставание, прочности и технологичности ещё нужна.
Файл DXF содержит все три сечения и по одному соседнему профилю; единицы мм.
'''
(HERE/'READ_ME.txt').write_text(notes,encoding='utf8')
import pypdfium2 as pdfium
pdfium.PdfDocument(HERE/'RK_textbook_sections.pdf')[0].render(scale=1.2).to_pil().save(HERE/'pdf_checked.png')
assert hashlib.sha256(NB.read_bytes()).hexdigest()==digest
