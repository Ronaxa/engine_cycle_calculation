"""Dimensioned read-only geometry study: TK stator 12 deg, ST stator 8 deg."""
import ast
import contextlib
import copy
import io
import json
import math
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pypdfium2 as pdfium
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from update_engine_pdf import root_scalar

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT/'pi_k = 5'/'turbine_manual_calculator.ipynb'
OUT = ROOT/'output'/'flowpath_8deg'
OUT.mkdir(parents=True,exist_ok=True)
ns = dict(np=np,pd=pd,math=math,copy=copy,warnings=warnings,
          root_scalar=root_scalar,display=lambda *args:None)
with contextlib.redirect_stdout(io.StringIO()):
    notebook = json.loads(SOURCE.read_text(encoding='utf-8'))
    for i,cell in enumerate(notebook['cells']):
        if i>50:
            break
        if cell['cell_type']!='code':
            continue
        tree=ast.parse(''.join(cell['source']))
        tree.body=[n for n in tree.body if not isinstance(n,(ast.Import,ast.ImportFrom))]
        exec(compile(tree,'notebook','exec'),ns)

# Geometrical experiment only: preserve calculated annulus heights and rotor widths.
# Only extend the ST stator and its downstream axial gap.
factor=math.tan(math.radians(12))/math.tan(math.radians(8))
stages=[]
for name,key in [('ТК','rt'),('СТ','rs')]:
    r=copy.deepcopy(ns[key])
    if name=='СТ':
        r['b_c']*=factor
        r['s_c']*=factor
    stages.append((name,r))
transition_mm=ns['transition_length'](ns['rt'],ns['rs'])*1000
segments=[]
x=0.
for name,r in stages:
    for label,length,h0,h1,kind in [
        (f'СА {name}',r['b_c']*1000,r['l_sa_in']*1000,r['l_sa_exit']*1000,'SA'),
        (f'СА-РК {name}',r['s_c']*1000,r['l_sa_exit']*1000,r['l1']*1000,'gap'),
        (f'РК {name}',r['b_l']*1000,r['l1']*1000,r['l2']*1000,'RK'),
    ]:
        segments.append(dict(label=label,x0=x,x1=x+length,h0=h0,h1=h1,kind=kind))
        x+=length
    if name=='ТК':
        segments.append(dict(label='Переход ТК-СТ',x0=x,x1=x+transition_mm,
                             h0=r['l2']*1000,h1=stages[1][1]['l_sa_in']*1000,kind='gap'))
        x+=transition_mm
total=x
hub=stages[0][1]['D_hub']*1000
for i,seg in enumerate(segments):
    seg['angle']=math.degrees(math.atan2(seg['h1']-seg['h0'],seg['x1']-seg['x0']))
    if seg['kind']=='SA':
        assert abs(seg['angle']-(12 if seg['label']=='СА ТК' else 8))<1e-8
    if i:
        assert abs(seg['h0']-segments[i-1]['h1'])<1e-7

pdfmetrics.registerFont(TTFont('Arial','C:/Windows/Fonts/arial.ttf'))
pdfmetrics.registerFont(TTFont('ArialB','C:/Windows/Fonts/arialbd.ttf'))
W,H=1200,850
target=OUT/'flowpath_12_8deg_with_heights.pdf'
c=canvas.Canvas(str(target),pagesize=(W,H))
c.setTitle('Проточная часть: СА ТК 12°, СА СТ 8°')
def text(x,y,s,size=11,bold=False,align='left',color='#182d3b'):
    c.setFillColor(HexColor(color));c.setFont('ArialB' if bold else 'Arial',size)
    getattr(c,{'left':'drawString','center':'drawCentredString','right':'drawRightString'}[align])(x,y,str(s))
def line(x0,y0,x1,y1,color='#263b48',width=.7):
    c.setStrokeColor(HexColor(color));c.setLineWidth(width);c.line(x0,y0,x1,y1)
def arrow(x,y,direction):
    line(x,y,x+direction*5,y+2.5,width=.7);line(x,y,x+direction*5,y-2.5,width=.7)
def dim(x0,x1,y,label):
    line(x0,y,x1,y);arrow(x0,y,1);arrow(x1,y,-1)
    text((x0+x1)/2,y+7,label,10,align='center')
def height_dim(edge_x, dimension_x, bottom, top, height):
    color='#27536a'
    line(edge_x,bottom,dimension_x,bottom,color,.5)
    line(edge_x,top,dimension_x,top,color,.5)
    line(dimension_x,bottom,dimension_x,top,color,.7)
    for y,direction in ((bottom,1),(top,-1)):
        for side in (-1,1):
            line(dimension_x,y,dimension_x+side*2.7,y+direction*5,color,.7)
    c.saveState()
    c.translate(dimension_x-7,(bottom+top)/2)
    c.rotate(90)
    text(0,0,f'{height:.3f}'.replace('.',','),11,True,'center',color)
    c.restoreState()
text(42,808,'ПРОТОЧНАЯ ЧАСТЬ ТК И СТ',23,True)
text(42,782,'СА ТК: 12° | СА СТ: 8° | πк = 5 | постоянная втулка | все размеры в мм',13)
text(42,760,'Предварительная размерная схема. Высоты и ширины РК сохранены; потери и рабочая точка заново не согласовывались.',10)
scale=min((W-220)/total,13.3)
X=lambda value:(W-scale*total)/2+scale*value
Y=lambda height:385+scale*height
for seg in segments:
    x0,x1=X(seg['x0']),X(seg['x1']);y0,y1=Y(seg['h0']),Y(seg['h1'])
    fill={'SA':'#d7eaf4','RK':'#f9dfbf','gap':'#f3f5f6'}[seg['kind']]
    c.setFillColor(HexColor(fill));c.setStrokeColor(HexColor('#98a7af'))
    path=c.beginPath();path.moveTo(x0,Y(0));path.lineTo(x1,Y(0));path.lineTo(x1,y1);path.lineTo(x0,y0);path.close()
    c.drawPath(path,stroke=1,fill=1)
    line(x0,y0,x1,y1,width=2)
    if seg['kind']!='gap':
        label_x=(x0+x1)/2-(10 if seg['kind']=='RK' else 0)
        text(label_x,Y((seg['h0']+seg['h1'])/4),seg['label'],15,True,'center')
        shown_angle=0. if abs(seg['angle'])<1e-6 else seg['angle']
        text((x0+x1)/2,(y0+y1)/2+15,f"{shown_angle:.0f}°",12,True,'center')
        # Dimensions are taken at the edge plane. Extension lines reach the
        # offset dimension line without following the sloped contour.
        if seg['kind']=='SA':
            height_dim(x0,x0+24,Y(0),y0,seg['h0'])
        height_dim(x1,x1-17,Y(0),y1,seg['h1'])
    for xk in (x0,x1):
        line(xk,Y(0)-4,xk,312,color='#9daab2',width=.45)
    if seg['kind']=='gap':
        mid=(x0+x1)/2
        line(mid,(y0+y1)/2+4,mid,(y0+y1)/2+51,color='#5a6c76')
        label='Переход' if 'Переход' in seg['label'] else 'Зазор'
        text(mid,(y0+y1)/2+66,label,10,align='center')
        text(mid,(y0+y1)/2+52,f"{seg['angle']:.2f}°",10,align='center')
        dim(x0,x1,319,f"{seg['x1']-seg['x0']:.3f}")
    else:
        dim(x0,x1,351,f"{seg['x1']-seg['x0']:.3f}")
line(X(0),Y(0),X(total),Y(0),width=2)
text(X(total),253,f'Втулка Ø{hub:.3f}',12,True,'right')
dim(X(0),X(total),278,f'L = {total:.3f}')
for xx in (X(0),X(total)):
    line(xx,312,xx,272,color='#9daab2',width=.45)
text(42,239,'Высоты канала и диаметры по расчётной огибающей лопаток',13,True)
headers=['Участок','Входная высота','Выходная высота','Ø наружный, вход','Ø наружный, выход','Осевая длина']
cols=[42,225,400,575,795,1000]
for xx,label in zip(cols,headers):text(xx,216,label,10,True)
for i,seg in enumerate(s for s in segments if s['kind']!='gap'):
    yy=194-i*22
    vals=[seg['label'],f"{seg['h0']:.3f}",f"{seg['h1']:.3f}",f"{hub+2*seg['h0']:.3f}",f"{hub+2*seg['h1']:.3f}",f"{seg['x1']-seg['x0']:.3f}"]
    line(42,yy-7,1150,yy-7,color='#d2dbe1',width=.4)
    for xx,value in zip(cols,vals):text(xx,yy,value,11)
text(42,91,'На РК показан один размер высоты, одинаковый на входе и выходе. Углы указаны над контуром.',10)
text(42,73,'Показана огибающая лопаток. Радиальный зазор над РК 0,4 мм не включён в табличные наружные диаметры.',10)
text(42,55,'Изменён только СА СТ и его осевой зазор. Геометрия ТК и длина перехода сохранены. Нужен пересчёт решётки СТ.',10)
c.save()
doc=pdfium.PdfDocument(str(target));doc[0].render(scale=1.5).to_pil().save(OUT/'flowpath_12_8deg_with_heights.png')
print('OUTPUT',target)
print('TOTAL_LENGTH_MM',total)
for seg in segments:print(seg)
