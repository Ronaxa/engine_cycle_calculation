"""Export the six approved/current section contours, without changing geometry."""
import json
import math
import os
import sys
from pathlib import Path

for name in ('codex_wang_deps', 'codex_turbine_ezdxf', 'codex_turbine_ezdxf_deps'):
    sys.path.insert(0, str(Path(os.environ.get('TEMP', '/tmp')) / name))
import numpy as np
import ezdxf
from ezdxf import zoom
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def bezier(cp, t):
    n = len(cp) - 1
    return np.array([math.comb(n, j) * t**j * (1-t)**(n-j) for j in range(n+1)]).T @ cp


def sample_curve(curve, t):
    if curve['type'] == 'bezier':
        return bezier(np.asarray(curve['points_mm']), t)
    angles = curve['start_rad'] + t*(curve['end_rad']-curve['start_rad'])
    return np.asarray(curve['center_mm']) + curve['radius_mm']*np.column_stack([np.cos(angles), np.sin(angles)])


def add_contour(ms, section, transform, sign, layer):
    endpoints = []
    expected = []
    for curve in section['curves']:
        t = np.linspace(0, 1, 101)
        points = transform(sample_curve(curve, t))
        endpoints.append((points[0], points[-1]))
        if curve['type'] == 'bezier':
            cp = transform(curve['points_mm'])
            entity = ms.add_open_spline(np.column_stack([cp, np.zeros(len(cp))]), degree=len(cp)-1, dxfattribs={'layer': layer})
            expected.append((entity.dxf.handle, 'SPLINE', points))
        else:
            center = transform(curve['center_mm'])
            radius = curve['radius_mm']
            scaled_radius = np.linalg.norm(transform(np.array(curve['center_mm']) + [radius, 0.])-center)
            a0, a1 = curve['start_rad'], curve['end_rad']
            # det(transform)=sign; DXF ARC is always counterclockwise.
            if sign*(a1-a0) < 0:
                points = points[::-1]
            aa = np.degrees(np.arctan2(points[[0, -1], 1]-center[1], points[[0, -1], 0]-center[0]))
            entity = ms.add_arc(center, scaled_radius, float(aa[0] % 360), float(aa[1] % 360), dxfattribs={'layer': layer})
            expected.append((entity.dxf.handle, 'ARC', points))
    for j in range(len(endpoints)):
        np.testing.assert_allclose(endpoints[j][1], endpoints[(j+1) % len(endpoints)][0], atol=1e-8)
    return expected


def read_verified_dxf(path, expected):
    loaded = ezdxf.readfile(path)
    audit = loaded.audit()
    assert not audit.errors and not audit.fixes
    assert loaded.units == 4

    max_error = 0.
    for handle, kind, points in expected:
        entity = loaded.entitydb[handle]
        if kind == 'SPLINE':
            actual = np.array(list(entity.construction_tool().points(np.linspace(0, 1, 101))))[:, :2]
        else:
            start = entity.dxf.start_angle
            sweep = (entity.dxf.end_angle-start) % 360
            angles = np.radians(start + np.linspace(0, 1, 101)*sweep)
            actual = np.array(entity.dxf.center)[:2] + entity.dxf.radius*np.column_stack([np.cos(angles), np.sin(angles)])
        error = float(np.max(np.abs(actual-points)))
        max_error = max(max_error, error)
        np.testing.assert_allclose(actual, points, atol=1e-8)

    return loaded, max_error


def export_profiles(sections):
    doc = ezdxf.new('R2010', units=4)
    doc.header['$MEASUREMENT'] = 1
    doc.styles.new('Labels', dxfattribs={'font': 'arial.ttf'})
    ms = doc.modelspace()
    doc.layers.new('CONSTRUCTION_CIRCLES', dxfattribs={'color': 3})
    doc.layers.new('LABELS', dxfattribs={'color': 7})
    expected = []

    def label(text, pos, height=0.8):
        ms.add_text(text, dxfattribs={'height': height, 'layer': 'LABELS', 'style': 'Labels'}).set_placement(pos)

    for i, section in enumerate(sections):
        row = section['row']
        layer = ('SA' if i < 3 else 'RK') + '_' + ('ROOT', 'MID', 'TIP')[i % 3]
        doc.layers.new(layer, dxfattribs={'color': 7})
        sign = 1 if i < 3 else -1
        offset = np.array([15. + (i % 3)*40., 35. if i < 3 else 0.])
        def transform(points):
            z = np.asarray(points)
            return np.stack([sign*z[..., 1], -z[..., 0]], axis=-1) + offset
        expected.extend(add_contour(ms, section, transform, sign, layer))
        circle = section.get('construction_circle', {'center_mm': row['max_circle_center_mm'], 'diameter_mm': row['max_thickness_mm']})
        ms.add_circle(transform(circle['center_mm']), circle['diameter_mm']/2, dxfattribs={'layer': 'CONSTRUCTION_CIRCLES'})
        if 'aux_circle' in section:
            aux = section['aux_circle']
            ms.add_circle(transform(aux['center_mm']), aux['diameter_mm']/2, dxfattribs={'layer': 'CONSTRUCTION_CIRCLES'})
        title = ('СА' if i < 3 else 'РК') + ' — ' + row['section']
        label(title, offset + [-10, 4], 1.1)
        label(f"ba={row['ba_mm']:.3f}; b={row['chord_mm']:.3f}; t={row['pitch_mm']:.3f} мм", offset + [-10, -15], .65)
        label(f"Dmax={row['max_thickness_mm']:.3f}; Dвх={row['diameter_le_mm']:.3f}; Dвых={row['diameter_te_mm']:.3f} мм", offset + [-10, -16.3], .65)

    label('Силовая турбина — шесть сечений СА и РК', [5, 45], 1.6)
    label('Единицы: мм. Геометрия 1:1. Окружности — отдельный вспомогательный слой.', [5, -21], .8)
    label('РК: одобренная втулка; среднее — плавный вариант с дополнительной окружностью D1 мм.', [5, -23], .8)
    label('Среднее РК: осевой прострел 0.209 мм, горло 4.000 мм. СА и периферия — прежние.', [5, -25], .8)
    label('Втулка РК: горло 3.641 мм вместо исходных 3.814 мм. Геометрический эскиз.', [5, -27], .8)
    zoom.extents(ms)
    path = HERE / 'ST_SA_RK_updated_profiles.dxf'
    doc.saveas(path)


    loaded, max_error = read_verified_dxf(path, expected)
    fig, ax = plt.subplots(figsize=(16, 10))
    for _, _, points in expected:
        ax.plot(points[:, 0], points[:, 1], color='#17649a', lw=1.4)
    for entity in loaded.modelspace().query('CIRCLE'):
        ax.add_patch(plt.Circle(tuple(entity.dxf.center)[:2], entity.dxf.radius, fill=False, color='#188b70', lw=1))
    for entity in loaded.modelspace().query('TEXT'):
        x, y, _ = entity.dxf.insert
        ax.text(x, y, entity.dxf.text, fontsize=entity.dxf.height*8, va='baseline')
    ax.set_aspect('equal')
    ax.autoscale_view()
    ax.axis('off')
    fig.savefig(HERE / 'ST_SA_RK_updated_profiles_dxf_preview.png', dpi=160, bbox_inches='tight')
    report = {'sections': 6, 'units': 'mm', 'scale': '1:1', 'audit_errors': 0, 'max_roundtrip_error_mm': max_error, 'entity_counts': {kind: len(loaded.modelspace().query(kind)) for kind in ('SPLINE', 'ARC', 'CIRCLE', 'TEXT')}}
    (HERE / 'dxf_verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(path)
    print(json.dumps(report))


if __name__ == '__main__':
    import argparse
    from cascade_sheet import export_cascade_sheet

    parser = argparse.ArgumentParser(description='Экспорт профилей и листа решёток силовой турбины.')
    parser.add_argument('--sheet-only', action='store_true', help='Выгрузить только лист решёток.')
    args = parser.parse_args()
    sections = json.loads((HERE / 'sections.json').read_text(encoding='utf-8'))
    if not args.sheet_only:
        export_profiles(sections)
    export_cascade_sheet(sections, HERE, add_contour, sample_curve, read_verified_dxf)
