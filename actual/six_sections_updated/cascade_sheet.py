"""Build an A1 drawing of the six sections as paired cascades."""

import json
import math

import ezdxf
from ezdxf import zoom
from ezdxf.addons.drawing import Frontend, RenderContext
from ezdxf.addons.drawing.config import BackgroundPolicy, Configuration
from ezdxf.addons.drawing.matplotlib import MatplotlibBackend
from ezdxf.enums import TextEntityAlignment
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.spatial import cKDTree


PAGE_W, PAGE_H = 841, 594
PROFILE_SCALE = 6
SPEED_SCALE = .18


def nearest_wall(point, contour):
    start = contour[:-1]
    segments = contour[1:] - start
    norm_squared = np.einsum('ij,ij->i', segments, segments)
    fraction = np.divide(
        np.einsum('ij,ij->i', point-start, segments), norm_squared,
        out=np.zeros(len(start)), where=norm_squared > 0,
    )
    nearest = start + np.clip(fraction, 0, 1)[:, None]*segments
    return np.min(np.linalg.norm(nearest-point, axis=1))


def wall_intersections(contour, axial_x):
    a, b = contour[:-1], contour[1:]
    cuts = (a[:, 0] > axial_x) != (b[:, 0] > axial_x)
    start, end = a[cuts], b[cuts]
    return start[:, 1]+(end[:, 1]-start[:, 1])*(axial_x-start[:, 0])/(end[:, 0]-start[:, 0])


def passage_geometry(contour, pitch):
    neighbor = contour + [0, pitch]
    distances, neighbors = cKDTree(neighbor).query(contour)
    index = np.argmin(distances)
    contacts = np.array([contour[index], neighbor[neighbors[index]]])
    throat = contacts.mean(axis=0)
    circles = []
    inlet = contour[:, 0].min()
    for x in np.linspace(inlet, throat[0], 7)[1:-1]:
        left, right = wall_intersections(contour, x), wall_intersections(neighbor, x)
        if not len(left) or not len(right) or left.max() >= right.min():
            continue
        y = brentq(lambda y: nearest_wall([x, y], contour)-nearest_wall([x, y], neighbor),
                   left.max(), right.min())
        center = np.array([x, y])
        circles.append((center, min(nearest_wall(center, contour), nearest_wall(center, neighbor))))
    circles.append((throat, min(nearest_wall(throat, contour), nearest_wall(throat, neighbor))))
    return circles, contacts, float(distances[index])


def rotor_design_step(section):
    """Относительный шаг РК по формуле учебника, с. 82."""
    inlet, outlet = section['beta1'], section['beta2']
    turn = 180-inlet-outlet
    thickness = section['max_thickness_mm']/section['chord_mm']
    if not (turn > 0 and min(inlet, outlet) > 0 and 0 <= thickness < 1):
        raise ValueError('Углы или толщина РК вне области формулы относительного шага.')
    sine_ratio = math.sin(math.radians(inlet))/math.sin(math.radians(outlet))
    return .60*(180/turn*sine_ratio)**(1/3)*(1-thickness)


def draw_sheet(doc, sections, flow, add_contour, sample_curve):
    ms = doc.modelspace()
    doc.styles.new('SheetText', dxfattribs={'font': 'arial.ttf'})
    for name, color, weight in (
        ('FRAME', 7, 25), ('LABELS', 7, 18),
        ('PASSAGE', 8, 13), ('CONSTRUCTION', 8, 13), ('DIMENSIONS', 7, 18),
        ('THROATS', 174, 25), ('ABSOLUTE', 152, 25),
        ('RELATIVE', 174, 25), ('BLADE_SPEED', 8, 18),
    ):
        doc.layers.new(name, dxfattribs={'color': color, 'lineweight': weight})

    def label(value, point, size=3.1, *, center=False, layer='LABELS'):
        alignment = TextEntityAlignment.MIDDLE_CENTER if center else TextEntityAlignment.MIDDLE_LEFT
        ms.add_text(value, dxfattribs={'height': size, 'style': 'SheetText', 'layer': layer}).set_placement(point, align=alignment)

    def line(a, b, layer='DIMENSIONS'):
        ms.add_line(a, b, dxfattribs={'layer': layer})

    def arrow(a, b, layer, size=2.2):
        a, b = np.asarray(a), np.asarray(b)
        direction = (b-a)/np.linalg.norm(b-a)
        normal = np.array([-direction[1], direction[0]])
        line(a, b, layer)
        for side in (-1, 1):
            line(b, b-size*direction+side*.37*size*normal, layer)

    def dim(a, b, label_prefix, *, base=None, angle=0, distance=None):
        overrides = dict(dimlfac=1/PROFILE_SCALE, dimtxt=3.15, dimasz=2.25,
                         dimexo=1., dimexe=1.6, dimgap=1.7, dimdec=3, dimtxsty='SheetText')
        style = dict(layer='DIMENSIONS')
        if distance is None:
            obj = ms.add_linear_dim(base, a, b, angle=angle, text=label_prefix+'<>',
                                    override=overrides, dxfattribs=style)
        else:
            obj = ms.add_aligned_dim(a, b, distance, text=label_prefix+'<>',
                                     override=overrides, dxfattribs=style)
        obj.render()

    def edge_callout(point, offset, diameter):
        elbow = np.asarray(point)+offset
        arrow(elbow, point, 'DIMENSIONS', size=1.7)
        line(elbow+[-25,0],elbow)
        label(f'Ø{diameter:.3f}', elbow+[-24,3.8], 3.1)

    ms.add_lwpolyline([(20,10),(831,10),(831,584),(20,584)], close=True, dxfattribs={'layer':'FRAME'})
    label('Силовая турбина · решётки лопаток', (425,570), 7.5, center=True)
    label('Сопловой аппарат', (425,549), 5.4, center=True)
    label('Рабочее колесо', (425,330), 5.4, center=True)
    line((28,343),(822,343),'FRAME')
    line((28,141),(822,141),'FRAME')
    label('Треугольники скоростей РК · расчётный режим', (425,130), 4.1, center=True)

    expected = []
    axes_x = (160,425,690)
    for i, section in enumerate(sections):
        row = section['row']
        stator = i < 3
        sign = 1 if stator else -1
        pitch = row['pitch_mm']
        x_center = axes_x[i%3]
        y_le = 487 if stator else 273
        contour = np.concatenate([sample_curve(c, np.linspace(0,1,801)) for c in section['curves']])
        np.testing.assert_allclose(contour[0], contour[-1], atol=1e-8)
        x_coords = sign*np.r_[contour[:, 1],contour[:, 1]+pitch]*PROFILE_SCALE
        origin = np.array([x_center-(x_coords.max()+x_coords.min())/2, y_le])
        x_min = origin[0]+x_coords.min()

        def place(points, step=0):
            axial, circumferential = np.asarray(points).T
            return PROFILE_SCALE*np.stack([sign*(circumferential+step),-axial],axis=-1)+origin

        for position, step in enumerate((0.,pitch)):
            layer = f'PROFILES_{i+1}_{position+1}'
            doc.layers.new(layer, dxfattribs={'color': 7, 'lineweight': 35})
            expected.extend(add_contour(ms,section,lambda pts:place(pts,step),sign,layer))

        arcs = sorted((c for c in section['curves'] if c['type']=='arc'),key=lambda c:c['center_mm'][0])
        le, te = arcs[0], arcs[-1]
        head = np.asarray(le['center_mm'])-[le['radius_mm'],0]
        tail = np.asarray(te['center_mm'])+[te['radius_mm'],0]
        np.testing.assert_allclose([tail[0]-head[0],np.linalg.norm(tail-head)],[row['ba_mm'],row['chord_mm']],atol=1e-7)
        p_head, p_tail = place([head,tail])
        neighbor_head, neighbor_tail = place([head,tail],pitch)
        p_left = min((p_head,neighbor_head),key=lambda p:p[0])
        p_right = max((p_head,neighbor_head),key=lambda p:p[0])
        circles, contacts, throat = passage_geometry(contour,pitch)
        if abs(throat-row['measured_gap_mm'])>.025 or throat<=0:
            raise ValueError(f'Горло {row["row"]} / {row["section"]} не соответствует исходным данным.')
        circle_top = max(place(center)[1]+radius*PROFILE_SCALE for center,radius in circles)
        pitch_dim_y = max(y_le+(34 if stator else 22), circle_top+5)
        dim(p_left,p_right,'t = ',base=(x_center,pitch_dim_y))
        dim(p_head,p_tail,'bₐ = ',base=(x_min-15,y_le),angle=90)
        chord_head, chord_tail = (neighbor_head,neighbor_tail) if stator else (p_head,p_tail)
        line(chord_head,chord_tail,'CONSTRUCTION')
        dim(chord_head,chord_tail,'b = ',distance=31 if stator else 16)
        edge_callout(p_left,(-13,10),row['diameter_le_mm'])
        edge_callout(min((p_tail,neighbor_tail),key=lambda p:p[0]),(-14,-10),row['diameter_te_mm'])

        for center, radius in circles:
            ms.add_circle(place(center), radius*PROFILE_SCALE, dxfattribs={'layer':'PASSAGE'})
        throat_a, throat_b = place(contacts)
        line(throat_a,throat_b,'THROATS')
        for point in (throat_a,throat_b):
            ms.add_circle(point,.65,dxfattribs={'layer':'THROATS'})
        thickness_circle = section.get('construction_circle', {
            'center_mm': row['max_circle_center_mm'], 'diameter_mm': row['max_thickness_mm'],
        })
        auxiliary = (section['aux_circle'],) if 'aux_circle' in section else ()
        for c in (thickness_circle,*auxiliary):
            ms.add_circle(place(c['center_mm']),c['diameter_mm']*PROFILE_SCALE/2,
                          dxfattribs={'layer':'CONSTRUCTION'})

        title = ('Корневое сечение', 'Среднее сечение', 'Периферийное сечение')[i%3]
        label(title,(x_center,y_le+46),4.4,center=True)
        info_y = 393 if stator else 181
        label(f"Горло a = {row['measured_gap_mm']:.3f} мм   ·   cmax = {row['max_thickness_mm']:.3f} мм",
              (x_center,info_y),3.35,center=True)
        label(f"γ = {row['gamma_deg']:.2f}°   ·   t/b = {pitch/row['chord_mm']:.3f}",
              (x_center,info_y-9),3.35,center=True)
        if stator:
            label('Профиль СА · геометрический эскиз',(x_center,info_y-18),2.85,center=True)
        else:
            velocity = flow[i%3]
            np.testing.assert_allclose([velocity['beta1'],velocity['beta2']],[row['beta1'],row['beta2']],atol=.001)
            label(f"r = {velocity['r1']:.2f} мм   ·   β₁ = {row['beta1']:.2f}°   ·   β₂ = {row['beta2']:.2f}°",
                  (x_center,info_y-18),3.1,center=True)
            step_opt = rotor_design_step(row)
            formula_label = f"По формуле: t/b = {step_opt:.3f}   ·   b/t = {1/step_opt:.3f}"
            if i%3==1:
                ideal_count = 2*np.pi*velocity['r1']/(step_opt*row['chord_mm'])
                formula_label += f"   ·   Zрасч = {ideal_count:.2f}"
            label(formula_label, (x_center,info_y-27),3.1,center=True)

    for x, v in zip(axes_x, flow):
        origin = np.array([x,106])
        c1 = origin + SPEED_SCALE*np.array([-v['c1u'],-v['c1a']])
        w1 = c1 + [SPEED_SCALE*v['u1'],0]
        c2 = origin + SPEED_SCALE*np.array([v['c2u'],-v['c2a']])
        w2 = c2 + [SPEED_SCALE*v['u2'],0]
        for a,b,layer in ((origin,c1,'ABSOLUTE'),(origin,c2,'ABSOLUTE'),(origin,w1,'RELATIVE'),
                          (origin,w2,'RELATIVE'),(w1,c1,'BLADE_SPEED'),(w2,c2,'BLADE_SPEED')):
            arrow(a,b,layer)
        label(f"c₁ {v['c1']:.0f}   /   c₂ {v['c2']:.0f}", (x,53),3.1,center=True,layer='ABSOLUTE')
        label(f"w₁ {v['w1']:.0f}   /   w₂ {v['w2']:.0f}   /   u {v['u1']:.0f}", (x,45),3.1,center=True,layer='RELATIVE')
    label('Скорости в м/с. Масштаб векторов 5,56 м/с на 1 мм.', (34,30),3.1)
    label('Сечения 6:1  ·  Размеры в мм  ·  А1  ·  Лист 1', (713,23),3.65,center=True)
    rotor_counts = [round(2*np.pi*v['r1']/s['row']['pitch_mm']) for v,s in zip(flow,sections[3:])]
    if len(set(rotor_counts)) != 1:
        raise ValueError('Шаг РК и радиусы треугольников дают разные числа лопаток.')
    label(f'Расчёт πк = 5  ·  СТ 65 000 об/мин  ·  РК Z = {rotor_counts[0]}', (34,21),3.1)
    return expected


def export_cascade_sheet(sections, folder, add_contour, sample_curve, read_verified_dxf,
                         stem='ST_cascade_sheet_A1_formula'):
    if len(sections)!=6 or len({s['row']['row'] for s in sections[:3]})!=1 or any(s['row']['row']!='РК' for s in sections[3:]):
        raise ValueError('Ожидались три сечения СА, затем три сечения РК.')
    rotor_params = json.loads((folder.parent/'textbook_RK'/'parameters.json').read_text(encoding='utf-8'))
    flow = [section['flow'] for section in rotor_params['sections']]
    doc = ezdxf.new('R2010',units=4)
    doc.header['$MEASUREMENT'] = 1
    expected = draw_sheet(doc,sections,flow,add_contour,sample_curve)
    zoom.window(doc.modelspace(), (0,0), (PAGE_W,PAGE_H))
    path = folder/f'{stem}.dxf'
    doc.saveas(path)
    loaded, error = read_verified_dxf(path,expected)
    assert len(loaded.modelspace().query('DIMENSION'))==18
    assert len({loaded.entitydb[h].dxf.layer for h,_,_ in expected})==12

    plt.rcParams['pdf.fonttype'] = 42
    fig = plt.figure(figsize=(PAGE_W/25.4,PAGE_H/25.4),facecolor='white')
    ax = fig.add_axes([0,0,1,1])
    backend = MatplotlibBackend(ax,adjust_figure=False)
    Frontend(RenderContext(loaded),backend,config=Configuration(background_policy=BackgroundPolicy.WHITE)).draw_layout(
        loaded.modelspace(),finalize=True)
    ax.set(xlim=(0,PAGE_W),ylim=(0,PAGE_H),aspect='equal')
    ax.axis('off')
    pdf_folder = folder.parents[1]/'output'/'pdf'
    pdf_folder.mkdir(parents=True,exist_ok=True)
    fig.savefig(pdf_folder/path.with_suffix('.pdf').name)
    fig.savefig(path.with_suffix('.png'),dpi=100)
    plt.close(fig)
    print(f'{path} | 12 контуров, 18 размеров, отклонение DXF {error:.2g} мм')
