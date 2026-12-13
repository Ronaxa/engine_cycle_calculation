"""Smooth and more strongly curved tip cascade with the circle at 55% axial width."""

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
from build_mid_circle_quarter import view
from build_tip_circle_half import build_tip_half, DIAMETER
from build_two_parabola_trial import serialize
from profiles import Arc, Curve, cross, trace, unit

OFFSET = .50
TIP_FRACTION = .55
CIRCLE_OFFSET = -0.4851900802080895
SUCTION = (0.1048541938836, 2.4164538156153013, 0.8099274087032631, 5.134407338009447, -4.75042408220191, 5.049902756954023, -2.7286010245171797, -3.579007961992729, -7.735250718906716)
PRESSURE = (-0.198140544148689, 0.5527135815196949, 0.6121262352321658, 0.6191462487673801, -2.129944474125585, 0.07589602305518982, -3.382065145651816, -5.307942037185759, -7.882564331805386)
STEM = "ST_53272_Z48_tip_circle_55pct_curved"


def signed_curvature(wall):
    n = len(wall.points)-1
    t = np.linspace(0, 1, 2001)
    first = Curve(n*np.diff(wall.points, axis=0)).trace(t)
    second = Curve(n*(n-1)*np.diff(wall.points, n=2, axis=0)).trace(t)
    return cross(first, second)/np.linalg.norm(first, axis=1)**3


def wall_from_ordinates(original_ends, ordinates):
    leading, trailing = original_ends
    x = np.linspace(leading.points[0, 0], trailing.points[-1, 0], len(ordinates))
    wall = Curve(np.column_stack((x, ordinates)))
    np.testing.assert_allclose(wall.points[[0,-1]],
                               [leading.points[0], trailing.points[-1]+[0., OFFSET]], atol=1e-10)
    for i, original in ((0, leading), (-1, trailing)):
        step = np.diff(wall.points, axis=0)[i]
        tangent = np.diff(original.points, axis=0)[i]
        step_y = step[0]*tangent[1]/tangent[0]
        if i == 0:
            wall.points[1, 1] = wall.points[0, 1] + step_y
        else:
            wall.points[-2, 1] = wall.points[-1, 1] - step_y
        np.testing.assert_allclose(unit(np.diff(wall.points, axis=0)[i]), unit(tangent), atol=1e-10)
    assert np.max(signed_curvature(wall)) < -.01
    return wall


def build_curved_tip(row, previous=None):
    if previous is None:
        previous = build_tip_half(row)
    upper = wall_from_ordinates((previous[0], previous[1]), SUCTION)
    lower = wall_from_ordinates((previous[5].reverse(), previous[4].reverse()), PRESSURE)
    trailing = [Arc(arc.center+[0., OFFSET], arc.radius, arc.start, arc.end) for arc in previous[2:4]]
    return [upper, *trailing, lower.reverse(), *previous[-2:]]


def main():
    references, _, _ = sections_for_axial_case()
    row = references[5]["row"]
    pitch, width = row["pitch_mm"], row["ba_mm"]
    previous = build_tip_half(row)
    baseline = build_curved_tip(row, previous)
    baseline[0] = Curve(np.array([[0.022726087671020245, 0.1048541938836], [1.0741497075051387, 2.4164538156153013], [2.125573327339257, 0.785669893719722], [3.1769969471733757, 5.234851874221514], [4.228420567007494, -4.90573958897885], [5.279844186841612, 5.135800196835322], [6.331267806675731, -2.737547938986133], [7.38269142650985, -3.579007961992729], [8.434115046343969, -7.735250718906716]]))
    baseline[3] = Curve(np.array([[7.957008110270361, -7.882564331805386], [7.0137542752275355, -5.307942037185759], [6.070500440184709, -3.371336440042275], [5.127246605141884, 0.000810601417643], [4.183992770099057, -1.98027619792621], [3.2407389350562315, 0.535768055436774], [2.297485100013406, 0.626943742541877], [1.35423126497058, 0.5527135815196949], [0.41097742992775427, -0.198140544148689]]))
    old = Polygon(trace(baseline, 3000))
    curves = build_curved_tip(row, previous)
    upper, lower = curves[0], curves[3].reverse()
    profile = Polygon(trace(curves, 3000))
    neighbor = translate(profile, yoff=pitch)
    assert profile.is_valid and not profile.intersects(neighbor)
    overlap = np.ptp(np.asarray(profile.exterior.coords)[:,1])-pitch
    assert overlap > 0
    np.testing.assert_allclose(profile.bounds[2]-profile.bounds[0], width, atol=1e-8)
    gap = profile.distance(neighbor)
    old_gap = old.distance(translate(old, yoff=pitch))
    np.testing.assert_allclose(gap, old_gap, atol=1e-4, rtol=0)
    gap_ends = np.array([p.coords[0] for p in nearest_points(profile, neighbor)])
    center = Point(width*TIP_FRACTION, CIRCLE_OFFSET)
    rad = DIAMETER/2
    assert profile.covers(center)
    np.testing.assert_allclose(center.distance(profile.boundary), rad, atol=1e-6, rtol=0)
    contacts = []
    for wall in (upper, lower):
        point = nearest_points(center, LineString(wall.trace(np.linspace(0, 1, 6001))))[1]
        np.testing.assert_allclose(center.distance(point), rad, atol=5e-6, rtol=0)
        contacts.append(point.coords[0])
    mic = maximum_inscribed_circle(profile, tolerance=1e-5)
    print(f"gap={gap:.6f}; old_gap={old_gap:.6f}; area={profile.area:.5f}; "
          f"Dmax={2*mic.length:.5f}; overlap={overlap:.5f}; "
          f"curvature_floor={-max(np.max(signed_curvature(upper)),np.max(signed_curvature(lower))):.5f}")
    for geom in (previous, curves):
        m = 1 if geom is previous else 0
        spine = np.concatenate([c.trace(np.linspace(0,1,1000)) for c in geom[:m+1]])
        trough = np.concatenate([c.reverse().trace(np.linspace(0,1,1000)) for c in geom[m+3:-2][::-1]])
        y = (np.interp(width/2,*spine.T)+np.interp(width/2,*trough.T))/2
        te = geom[m+2].center[1]
        print(f"mid-camber sag={(y-te/2)*width/np.hypot(width,te):.5f}; b={np.hypot(width,te):.5f}")

    fig, ax = plt.subplots(figsize=(8, 5.6), layout="constrained")
    fig.suptitle("РК СТ · периферийное сечение с более выраженным изгибом", fontsize=15)
    ax.set_title("Окружность Ø1,25 мм на 55% осевой ширины · входная кромка Ø0,507 мм", fontsize=10)
    ax.plot(*view(neighbor.exterior.coords).T, lw=1.5, color="#1e293b")
    ax.plot(*view(old.exterior.coords).T, "--", lw=1.1, color="#a6a6a6", label="Прежние обводы")
    ax.plot(*view(profile.exterior.coords).T, lw=1.65, color="#1e293b", label="Новые обводы")
    ax.add_patch(Circle(view(center.coords[0]), rad, ec="#285dba", fc="none", lw=1.4))
    ax.scatter(*view([center.coords[0], *contacts]).T, color="#285dba", s=15, zorder=5)
    ax.plot(*view(gap_ends).T, color="#228268", lw=1.45,
            label=f"Горло {gap:.3f} мм".replace(".", ","))
    ax.set(aspect="equal", ylim=(-width-.35,.4))
    ax.axis("off")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, -.11), ncols=3, frameon=False, fontsize=9)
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
    model.add_circle(view(center.coords[0]), rad, dxfattribs={"layer": "CIRCLE"})
    for point in contacts:
        model.add_point(view(point), dxfattribs={"layer": "CONTACT"})
    model.add_line(*view(gap_ends), dxfattribs={"layer": "THROAT"})
    zoom.extents(model)
    cad.saveas(output.with_suffix(".dxf"))
    read_verified_dxf(output.with_suffix(".dxf"), expected)


if __name__ == "__main__":
    main()
