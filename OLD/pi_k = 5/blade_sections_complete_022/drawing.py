"""Write an editable full-size DXF and an enlarged A4 sheet for each method."""
import csv
from collections import Counter

import ezdxf
from ezdxf.enums import TextEntityAlignment
from ezdxf import zoom
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from profiles import (Arc, METHODS, ROOT, SOURCE, SECTION_NAMES, EXPORT,
                      check_profile, section, tangent)

LAYER = {
    # AutoCAD colour index, line weight (1/100 mm), plot colour, paper width (mm)
    'PROFILE': (7, 35, '#18232a', .39),
    'CHORD': (5, 13, '#526b80', .19),
    'AXES': (8, 13, '#839098', .14),
    'FLOW': (4, 18, '#276c7e', .22),
    'METAL': (30, 18, '#97532e', .21),
    'NOTES': (7, 18, '#1b2932', .2),
    'SHEET': (8, 13, '#aeb8bf', .15),
}
DASHES = {'CHORD': (0,(4,2)), 'AXES': (0,(5,2,1,2))}
NAMES = {'Волков':'Метод Волкова', 'Wang':'Метод Wang'}
BASE = 'Сечения СА2 и РК2'


def number(val):
    return f'{val:.3f}'.replace('.', ',')


class Sheet:
    def __init__(self, pdf=False):
        self.paper = pdf
        # The PDF is A4 at 4:1; in DXF the geometry is drawn directly in model mm.
        self.layout = 1 if pdf else .5
        self.scale = 4 if pdf else 1
        if pdf:
            plt.rcParams.update({'pdf.fonttype':42, 'font.family':'DejaVu Sans'})
            self.fig = plt.figure(figsize=(297/25.4,210/25.4))
            self.ax = self.fig.add_axes([0,0,1,1], xlim=(0,297), ylim=(0,210), aspect='equal')
            self.ax.set_axis_off()
        else:
            self.doc = ezdxf.new('R2010',setup=True,units=4)
            self.doc.header['$MEASUREMENT'] = 1
            self.doc.styles.new('SectionText',dxfattribs={'font':'Arial.ttf'})
            for name,(aci,weight,_,_) in LAYER.items():
                self.doc.layers.new(name,dxfattribs={'color':aci,'lineweight':weight})
            self.doc.linetypes.new('CHORD_DASH',dxfattribs={'description':'Chord','pattern':[1.35,.90,-.45]})
            self.doc.linetypes.new('AXIS_CHAIN',dxfattribs={'description':'Centre line','pattern':[2.25,1.2,-.4,.25,-.4]})
            self.doc.layers.get('CHORD').dxf.linetype = 'CHORD_DASH'
            self.doc.layers.get('AXES').dxf.linetype = 'AXIS_CHAIN'
            self.ms = self.doc.modelspace()

    def line(self, a, b, layer, legend=False):
        if self.paper:
            *_,color,width = LAYER[layer]
            self.ax.plot(*np.array([a,b]).T, color=color, lw=width*72/25.4,
                         ls=DASHES.get(layer,'-'), solid_capstyle='round',zorder=1)
        else:
            if legend:
                # Keep the contour layer clean for selection or export into a CAD sketch.
                style = self.doc.layers.get(layer).dxf
                self.ms.add_line(a,b,dxfattribs={'layer':'NOTES','color':style.color,
                                 'linetype':style.linetype,'lineweight':style.lineweight})
            else:
                self.ms.add_line(a,b,dxfattribs={'layer':layer})

    def text(self, x, y, value, height, bold=False, align='left', layer='NOTES'):
        at = np.array([x,y])*self.layout
        if self.paper:
            self.ax.text(*at,value,fontsize=height*72/25.4,ha=align,va='baseline',
                         weight='semibold' if bold else 'normal',color=LAYER[layer][2])
        else:
            entity=self.ms.add_text(value,dxfattribs={'layer':layer,'style':'SectionText',
                                    'height':height*self.layout*.76})
            entity.set_placement(at,align={'left':TextEntityAlignment.LEFT,
                                           'center':TextEntityAlignment.CENTER}[align])

    def profile(self, curve, transform, mirror):
        if self.paper:
            pts = transform(curve.trace(np.linspace(0,1,161)))
            self.ax.plot(*pts.T,color=LAYER['PROFILE'][2],lw=.39*72/25.4,zorder=3,
                         solid_joinstyle='round',solid_capstyle='round')
        elif isinstance(curve, Arc):
            center = transform(curve.center)
            v = transform(curve.trace(np.array([0.,1.])))-center
            angles = np.rad2deg(np.arctan2(v[:,1],v[:,0]))
            if mirror*(curve.end-curve.start)<0:
                angles=angles[::-1]
            self.ms.add_arc(center,curve.radius,*angles,dxfattribs={'layer':'PROFILE'})
        else:
            xy=transform(curve.points)
            xyz=np.column_stack([xy,np.zeros(len(xy))])
            self.ms.add_open_spline(xyz,degree=len(xyz)-1,dxfattribs={'layer':'PROFILE'})


def draw_section(sheet, p, curves, column, index):
    mid_x = 53 + column*95.5
    top = 178 if index==0 else 89
    mirror = 1 if index==0 else -1
    le,te = np.array(p['le']),np.array(p['te'])
    chord = te-le
    start = np.array([mid_x, top-13+1.8*index if sheet.paper else top-23])*sheet.layout
    start[0]-=sheet.scale*mirror*chord[1]/2

    def transform(xy):
        local = np.array(xy)-le
        return start+sheet.scale*np.stack([mirror*local[...,1],-local[...,0]],axis=-1)

    sheet.text(mid_x, top+.5, f"{p['row']}  ·  {SECTION_NAMES[column]}", 3.65, True,'center')
    for origin in [le,te]:
        sheet.line(transform(origin-[0,1.2]),transform(origin+[0,1.2]),'AXES')
    sheet.line(transform(le-[2.4,0]),transform(le+[3.8,0]),'AXES')
    sheet.line(transform(le),transform(te),'CHORD')

    for pt, angle, direction, layer in [
        (le, 90-p['in_flow'], -1,'FLOW'), (te, p['out_flow']-90, 1,'FLOW'),
        (le, 90-p['in_metal'],-1,'METAL'),(te,p['out_metal']-90,1,'METAL')]:
        unit = direction*tangent(angle)
        # At small deviation the two directions nearly coincide. Their lengths
        # differ so both remain selectable and visible when zooming in CAD.
        length = 2.8 if layer=='FLOW' else 1.65
        if direction==1 and index==1:
            length *= .8
        sheet.line(transform(pt),transform(pt+length*unit),layer)
    for curve in curves:
        sheet.profile(curve,transform,mirror)

    gamma=np.rad2deg(np.arctan2(chord[0],-chord[1]))
    chi=180-gamma-p['in_flow']
    a0,a1,delta,inc=(('α0л','α1л','δ1','i0') if index==0 else ('β1л','β2л','δ2','i1'))
    n=number
    annotation = [
        f"{a0} = {n(p['in_metal'])}°     {a1} = {n(p['out_metal'])}°     {delta} = {n(p['out_flow'])}°",
        f"{inc} = {n(p['in_metal']-p['in_flow'])}°     γ = {n(gamma)}°     χ = {n(chi)}°",
        f"b = {n(np.linalg.norm(chord))}     bₓ = {n(chord[0])}     a = {n(p['throat_mm'])}",
        f"Dвх = {n(2*p['r_le_mm'])}     Dвых = {n(2*p['r_te_mm'])}     t = {n(p['pitch_mm'])}",
    ]
    for j,value in enumerate(annotation):
        sheet.text(mid_x,top-65.4-4.9*j,value,2.4,align='center')
    return transform(le),transform(te)


def draw(sheet, method, profiles):
    sheet.text(6,199,'Профили второй ступени',5.3,True)
    sheet.text(6,191.6,NAMES[method],3.7)
    sheet.text(126,199,'Осевая координата направлена вниз. Размеры в мм.',3.)
    sheet.text(126,191.6,'Масштаб 4:1 при печати на A4, 100 %' if sheet.paper else
               'Масштаб модели 1:1, одна единица DXF равна 1 мм',2.9)
    for x,which,label in ((6,'PROFILE','профиль'),(41,'CHORD','хорда'),
                          (76,'AXES','оси'),(105,'METAL','лопаточный угол'),
                          (161,'FLOW','поток на входе и выходе')):
        sheet.line(np.array([x,186.5])*sheet.layout,np.array([x+7,186.5])*sheet.layout,which,legend=True)
        sheet.text(x+9,185.6,label,2.45)
    for y in [183.2,93.8]:
        sheet.line(np.array([6,y])*sheet.layout,np.array([291,y])*sheet.layout,'SHEET')
    chords = []
    for p,curves in profiles:
        chords.append(draw_section(sheet,p,curves,p['section']//2,int(p['row']=='РК2')))
    return chords


def verify_dxf(path, profiles, chords):
    doc=ezdxf.readfile(path)
    audit=doc.audit()
    if doc.units != 4 or audit.errors or audit.fixes:
        raise ValueError(f'Invalid DXF: {path}')
    ms=doc.modelspace()
    profile_entities = list(ms.query('*[layer=="PROFILE"]'))
    chord_entities = list(ms.query('LINE[layer=="CHORD"]'))
    if len(chord_entities)!=6:
        raise ValueError('Missing reference geometry')
    offset=0
    for (p,curves),(le,te),line in zip(profiles,chords,chord_entities,strict=True):
        np.testing.assert_allclose(np.array(line.dxf.start)[:2],le,atol=1e-8)
        np.testing.assert_allclose(np.array(line.dxf.end)[:2],te,atol=1e-8)
        np.testing.assert_allclose(np.linalg.norm(te-le),np.linalg.norm(np.subtract(p['te'],p['le'])))
        endpoints=[]
        for ent,curve in zip(profile_entities[offset:offset+len(curves)],curves,strict=True):
            if isinstance(curve, Arc):
                assert ent.dxftype()=='ARC'
                got=np.array(list(ent.vertices(list(ent.angles(13)))))[:,:2]
            else:
                assert ent.dxftype()=='SPLINE'
                assert ent.dxf.degree==len(curve.points)-1
                got=np.array(list(ent.construction_tool().points(np.linspace(0,1,13))))[:,:2]
            intended=curve.trace(np.linspace(0,1,13))-p['le']
            sign=1 if p['row']=='СА2' else -1
            expected=le+np.stack([sign*intended[:,1],-intended[:,0]],axis=1)
            if np.linalg.norm(got[-1]-expected[0]) < np.linalg.norm(got[0]-expected[0]):
                got=got[::-1]
            np.testing.assert_allclose(got,expected,rtol=0,atol=1e-7)
            endpoints.extend([tuple(np.round(got[0],7)),tuple(np.round(got[-1],7))])
        assert all(n==2 for n in Counter(endpoints).values())
        offset+=len(curves)
    assert offset==len(profile_entities)


