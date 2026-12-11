"""Refit the three current rotor leading edges to r1 = 0.03 ba."""

from pathlib import Path

import ezdxf
from ezdxf import zoom
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from scipy.optimize import brentq
from shapely.affinity import translate
from shapely.geometry import Point, Polygon
from shapely.ops import nearest_points

from build_sheet_46900 import add_contour, read_verified_dxf
from build_sheet_axial import sections_for_axial_case
from build_root_larger_fixed_circle import build_thick_root, DIAMETER as ROOT_DIAMETER
import build_mid_circle_quarter as mid
import build_tip_circle_quarter as tip
from build_two_parabola_trial import serialize
from profiles import Arc, Curve, cross, trace, unit

RADIUS_FACTOR = .03
# Axial joins, in mm, selected to keep the blends free of inflections.
NOSE_BLEND_END = ((.9, 1.11875), (.9, 1.475), (.9, 1.7125))
STEM = "ST_53272_Z48_leading_edges_textbook"


def taper_to_original(curve, axial_join, shift):
    t = brentq(lambda u: curve.trace(np.array([u]))[0, 0]-axial_join, 0, 1)
    levels = [curve.points]
    while len(levels[-1]) > 1:
        points = levels[-1]
        levels.append((1-t)*points[:-1]+t*points[1:])
    head = np.array([points[0] for points in levels])
    tail = Curve(np.array([points[-1] for points in reversed(levels)]))
    while len(head) < 6:
        w = (np.arange(1, len(head))/len(head))[:, None]
        head = np.vstack((head[0], w*head[:-1]+(1-w)*head[1:], head[-1]))
    # Reverse quintic smoothstep. The first and second derivatives
    # of the displacement vanish at the new nose and at the unchanged join.
    taper = np.array([1., 1., 1., 0., 0., 0.])
    while len(taper) < len(head):
        w = np.arange(1, len(taper))/len(taper)
        taper = np.r_[taper[0], w*taper[:-1]+(1-w)*taper[1:], taper[-1]]
    head += taper[:, None]*shift
    n = len(head)-1
    u = np.linspace(0, 1, 2001)
    first = Curve(n*np.diff(head, axis=0)).trace(u)
    second = Curve(n*(n-1)*np.diff(head, n=2, axis=0)).trace(u)
    assert np.min(first[:, 0]) > 0 and np.max(cross(first, second)) < 0
    return Curve(head), tail


def resize_nose(curves, radius, joins):
    old_pressure_arc, old_suction_arc = curves[-2:]
    nose_center = old_suction_arc.center + [radius-old_suction_arc.radius, 0.]
    suction_arc = Arc(nose_center, radius, old_suction_arc.start, old_suction_arc.end)
    pressure_arc = Arc(nose_center, radius, old_pressure_arc.start, old_pressure_arc.end)
    suction = curves[0]
    pressure = curves[-3].reverse()
    suction_shift = suction_arc.trace(np.array([1.]))[0]-suction.points[0]
    pressure_shift = pressure_arc.trace(np.array([0.]))[0]-pressure.points[0]
    nose_s, body_s = taper_to_original(suction, joins[0], suction_shift)
    nose_p, body_p = taper_to_original(pressure, joins[1], pressure_shift)
    for blend, original in ((nose_s, suction), (nose_p, pressure)):
        np.testing.assert_allclose(unit(blend.points[1]-blend.points[0]),
                                   unit(original.points[1]-original.points[0]), atol=1e-10)
    return [nose_s, body_s, *curves[1:-3], body_p.reverse(), nose_p.reverse(),
            pressure_arc, suction_arc]


def render():
    references, _, _ = sections_for_axial_case()
    cad = ezdxf.new("R2010", units=4)
    model = cad.modelspace()
    for name in ("PROFILE", "NOSE_ARC", "INSCRIBED_CIRCLE", "THROAT"):
        cad.layers.new(name)
    fig, grid = plt.subplots(2, 3, figsize=(13.2, 7.2), layout="constrained",
                             gridspec_kw={"height_ratios": [1, 2.45]})
    fig.suptitle("РК СТ · входные кромки по нижней границе методички", fontsize=17)
    expected = []
    labels = ("Корневое", "Среднее", "Периферийное")
    for i, title in enumerate(labels):
        row = references[3+i]["row"]
        width, pitch = row["ba_mm"], row["pitch_mm"]
        if i == 0:
            previous, _, center = build_thick_root(row)
            d = ROOT_DIAMETER
        else:
            module = mid if i == 1 else tip
            previous, _ = mid.build_quarter_section(row, i, module.SUCTION, module.PRESSURE)
            center = np.array([.25*width, mid.CENTER_OFFSET if i == 1 else .537350563986986])
            d = mid.DIAMETER if i == 1 else 1.25

        radius = RADIUS_FACTOR*width
        curves = resize_nose(previous, radius, NOSE_BLEND_END[i])
        outline = trace(curves, 2600)
        profile = Polygon(outline)
        adjacent = translate(profile, yoff=pitch)
        original = Polygon(trace(previous, 2600))
        old_gap = original.distance(translate(original, yoff=pitch))
        gap = profile.distance(adjacent)
        assert profile.is_valid and not profile.intersects(adjacent)
        np.testing.assert_allclose(profile.bounds[2]-profile.bounds[0], width, atol=1e-8)
        np.testing.assert_allclose(gap, old_gap, atol=1e-4, rtol=0)
        p = Point(center)
        assert profile.covers(p)
        np.testing.assert_allclose(p.distance(profile.boundary), d/2, atol=1e-5, rtol=0)
        gap_ends = np.array([q.coords[0] for q in nearest_points(profile, adjacent)])
        print(f"{title}: ba={width:.6f}; r1={radius:.6f}; d1={2*radius:.6f}; "
              f"gap={gap:.6f}; circle={2*p.distance(profile.boundary):.6f}; area={profile.area:.6f}")

        zoom_ax, profile_ax = grid[:, i]
        for ax in (zoom_ax, profile_ax):
            ax.set_aspect("equal")
            ax.axis("off")
        zoom_ax.plot(*mid.view(original.exterior.coords).T, "--", color="#a6a6a6", lw=1.2)
        zoom_ax.plot(*mid.view(outline).T, color="#1e293b", lw=1.5)
        for arc in curves[-2:]:
            zoom_ax.plot(*mid.view(arc.trace(np.linspace(0, 1, 150))).T, color="#ba3829", lw=2)
        zoom_ax.set(xlim=(-1.0, .75), ylim=(-1.15, .12))
        dimensions = f"{title} · Ø{previous[-1].radius*2:.3f} → Ø{2*radius:.3f} мм"
        zoom_ax.set_title(dimensions.replace(".", ","), fontsize=10)
        for section in (profile, adjacent):
            profile_ax.plot(*mid.view(section.exterior.coords).T, color="#1e293b", lw=1.4)
        profile_ax.plot(*mid.view(gap_ends).T, color="#228268", lw=1.4)
        profile_ax.add_patch(Circle(mid.view(center), d/2, ec="#285dba", fc="none", lw=1.2))
        profile_ax.set_title(f"Горло {gap:.3f} мм".replace(".", ","), fontsize=10)

        def transform(pts, step=0.):
            return mid.view(np.asarray(pts)+[0., step])+[36*i, 0.]

        for step in (0., pitch):
            entities = add_contour(model, dict(curves=serialize(curves)),
                                   lambda pts: transform(pts, step), -1, "PROFILE")
            for handle, _, _ in entities[-2:]:
                cad.entitydb[handle].dxf.layer = "NOSE_ARC"
            expected.extend(entities)
        model.add_circle(transform(center), d/2, dxfattribs={"layer": "INSCRIBED_CIRCLE"})
        model.add_line(*transform(gap_ends), dxfattribs={"layer": "THROAT"})

    fig.supxlabel("Верхний ряд — кромки крупно. Серый пунктир — прежний контур. "
                  "Красный — новая дуга скругления.", fontsize=9.5)
    output = Path(__file__).with_name(STEM)
    fig.savefig(output.with_suffix(".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    zoom.extents(model)
    cad.saveas(output.with_suffix(".dxf"))
    read_verified_dxf(output.with_suffix(".dxf"), expected)


if __name__ == "__main__":
    render()
