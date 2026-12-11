"""Enlarge the root circle about a fixed contact on the suction side."""

from pathlib import Path

import ezdxf
from ezdxf import zoom
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from shapely import maximum_inscribed_circle
from shapely.affinity import translate
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points

from build_sheet_46900 import add_contour, read_verified_dxf
from build_sheet_axial import sections_for_axial_case
from build_root_more_curved import MORE_CURVED
from build_two_parabola_trial import build_geometry, serialize
from profiles import Curve, cross, normal, trace, unit

DIAMETER = 2.90
# Pressure-side Bézier ordinates fitted to the enlarged circle, with the
# original edge positions and tangents fixed and clearance maximized.
PRESSURE_ORDINATES = (
    -.230417430209543, 1.026589404226511, -.163006948748997,
    -.398952823410375, .894922617041115, -1.307006962070328,
    -.331861708448256, -1.650640848486964, -2.653082170856456,
    -3.883266345729168,
)
STEM = "ST_53272_Z48_root_circle_290"


def view(points):
    axial, circumferential = np.asarray(points).T
    return np.stack((-circumferential, -axial), axis=-1)


def clear_suction_arc(curve, joint_step):
    """Keep both ends and tangents fixed while setting curvature at the circle."""
    points = curve.points.copy()
    while len(points) < 7:
        weights = (np.arange(1, len(points))/len(points))[:, None]
        points = np.vstack([points[0], weights*points[:-1] + (1-weights)*points[1:], points[-1]])
    first = 6*np.diff(points, axis=0)[joint_step]
    second = 30*np.diff(points, n=2, axis=0)[joint_step]
    change = (-.55*np.linalg.norm(first)**3 - cross(first, second))/(30*first[0])
    control = 4 if joint_step == -1 else 2
    points[control, 1] += change
    u = np.linspace(0, 1, 2001)
    d1 = Curve(6*np.diff(points, axis=0)).trace(u)
    d2 = Curve(30*np.diff(points, n=2, axis=0)).trace(u)
    assert np.min(d1[:, 0]) > 0 and np.max(cross(d1, d2)) < 0
    return Curve(points)


def build_thick_root(row):
    old_curves, _ = build_geometry(row, MORE_CURVED)
    old_pressure = old_curves[4].reverse()
    start, end = old_pressure.points[[0, -1]]
    axial = np.linspace(start[0], end[0], len(PRESSURE_ORDINATES))
    pressure = Curve(np.column_stack((axial, PRESSURE_ORDINATES)))
    np.testing.assert_allclose(pressure.points[[0, -1]], [start, end], atol=1e-10)
    for k in (0, -1):
        np.testing.assert_allclose(unit(np.diff(pressure.points, axis=0)[k]),
                                   unit(np.diff(old_pressure.points, axis=0)[k]), atol=1e-10)
    d2 = Curve(np.diff(pressure.points[:, 1], n=2)[:, None])
    assert np.max(d2.trace(np.linspace(0, 1, 2001))) < 1e-6

    curves = old_curves.copy()
    curves[:2] = [clear_suction_arc(old_curves[0], -1), clear_suction_arc(old_curves[1], 0)]
    curves[4] = pressure.reverse()
    contact = curves[0].points[-1]
    center = contact - (DIAMETER/2)*normal(unit(contact-curves[0].points[-2]))
    return curves, old_curves, center


def main():
    sections, _, _ = sections_for_axial_case()
    row = sections[3]["row"]
    pitch, width = row["pitch_mm"], row["ba_mm"]
    curves, old_curves, center = build_thick_root(row)
    contact = curves[0].points[-1]
    radius = DIAMETER/2
    old_pressure = old_curves[4].reverse()
    pressure = curves[4].reverse()
    baseline = Polygon(trace(old_curves, 2500))
    original_circle = maximum_inscribed_circle(baseline, tolerance=1e-5)
    original_center = np.asarray(original_circle.coords[0])
    original_contact_center = contact + (original_circle.length/radius)*(center-contact)
    np.testing.assert_allclose(original_contact_center, original_center, atol=5e-4)
    profile = Polygon(trace(curves, 3200))
    neighbor = translate(profile, yoff=pitch)
    assert profile.is_valid and not profile.intersects(neighbor)
    np.testing.assert_allclose(profile.bounds[2]-profile.bounds[0], width, atol=1e-8)
    gap = profile.distance(neighbor)
    gap_ends = np.array([p.coords[0] for p in nearest_points(profile, neighbor)])
    p = Point(center)
    assert profile.covers(p)
    np.testing.assert_allclose(p.distance(profile.boundary), radius, atol=1e-5, rtol=0)
    wall = LineString(pressure.trace(np.linspace(0, 1, 5001)))
    wall_contact = nearest_points(p, wall)[1]
    np.testing.assert_allclose(p.distance(wall_contact), radius, atol=1e-5, rtol=0)
    max_diameter = 2*maximum_inscribed_circle(profile, tolerance=1e-5).length
    overlap = profile.bounds[3]-profile.bounds[1]-pitch
    assert overlap > 0
    u = np.linspace(0, 1, 2001)
    suction_shift = max(np.max(np.abs((old.trace(u)-new.trace(u))[:, 1]))
                        for old, new in zip(old_curves[:2], curves[:2]))
    print(f"diameter={DIAMETER}; max_diameter={max_diameter:.6f}; "
          f"anchor={contact.tolist()}; nose_to_circle={center[0]:.4f}; "
          f"gap={gap:.6f}; area={profile.area:.4f}; overlap={overlap:.5f}; "
          f"bound={pitch-DIAMETER:.6f}; suction_shift={suction_shift:.6f}")

    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    ax.set_title("Корневое сечение РК СТ · окружность увеличена до Ø2,90 мм")
    for polygon in (profile, neighbor):
        ax.plot(*view(polygon.exterior.coords).T, lw=1.6, color="#1e293b")
    ax.plot(*view(old_pressure.trace(np.linspace(0, 1, 501))).T,
            "--", color="#a6a6a6", lw=1.2, label="Прежнее корытце")
    ax.plot(*view(pressure.trace(np.linspace(0, 1, 501))).T,
            color="#ba3829", lw=1.7, label="Новое корытце")
    ax.add_patch(Circle(view(original_center), original_circle.length, ec="#a6a6a6",
                        fc="none", lw=1.0, ls="--"))
    ax.add_patch(Circle(view(center), radius, ec="#285dba", fc="none", lw=1.35))
    ax.scatter(*view(contact), color="#285dba", s=18, zorder=5)
    ax.scatter(*view(wall_contact.coords[0]), color="#285dba", s=13, zorder=5)
    ax.annotate("Фиксированная точка\nна спинке", xy=view(contact), xytext=(-1.5, 0.05),
                fontsize=9, arrowprops=dict(arrowstyle="-", color="#285dba"), color="#285dba")
    ax.plot(*view(gap_ends).T, color="#228268", lw=1.7,
            label=f"Горло {gap:.3f} мм".replace(".", ","))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="lower center", bbox_to_anchor=(.50, -.10), ncols=3, frameon=False, fontsize=9)
    output = Path(__file__).with_name(STEM)
    fig.savefig(output.with_suffix(".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)

    cad = ezdxf.new("R2010", units=4)
    model = cad.modelspace()
    for layer in ("PROFILE", "CIRCLE", "CONTACT", "THROAT"):
        cad.layers.new(layer)
    expected = []
    for offset in (0., pitch):
        expected.extend(add_contour(model, dict(curves=serialize(curves)),
                                    lambda pts: view(np.asarray(pts)+[0., offset]), -1, "PROFILE"))
    model.add_circle(view(center), radius, dxfattribs={"layer": "CIRCLE"})
    model.add_point(view(contact), dxfattribs={"layer": "CONTACT"})
    model.add_point(view(wall_contact.coords[0]), dxfattribs={"layer": "CONTACT"})
    model.add_line(*view(gap_ends), dxfattribs={"layer": "THROAT"})
    zoom.extents(model)
    cad.saveas(output.with_suffix(".dxf"))
    read_verified_dxf(output.with_suffix(".dxf"), expected)


if __name__ == "__main__":
    main()
