"""Middle rotor section fitted to an inscribed circle at 35% axial width."""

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
from build_two_parabola_trial import TRIAL_PARAMETERS, build_geometry, measure, serialize
from profiles import Curve, trace, unit

X_FRACTION, DIAMETER = .35, 1.77
CENTER_OFFSET = -0.48483418617017765
# Bézier ordinates fitted with fixed edge contacts/tangents and fixed throat.
SUCTION = (0.152696021094068, 2.679863316459004, -0.8972230378333511, 7.353321822168224, -4.766595189273232, 2.2393902500847984, -3.346376983051111, -2.684746641340727, -4.2715354224963615, -5.569455606959392, -6.891385688169939)
PRESSURE = (-0.383257276541413, 0.03066924472663, -0.91054946447671, -1.8906503608962972, -1.1181997722749044, -2.817065469891501, -2.9435282570775114, -4.1048435865485065, -5.131636246307983, -6.166716930298136, -7.201897614288315)
STEM = "ST_53272_Z48_mid_circle_35pct"


def view(points):
    axial, circumferential = np.asarray(points).T
    return np.stack((-circumferential, -axial), axis=-1)


def fit_wall(first, last, ordinates):
    start, end = first[0], last[-1]
    wall = Curve(np.column_stack((np.linspace(start[0], end[0], len(ordinates)), ordinates)))
    np.testing.assert_allclose(wall.points[[0, -1]], [start, end], atol=1e-10)
    adjoining = (first[1]-start, end-last[-2])
    for step, tangent in zip(np.diff(wall.points, axis=0)[[0,-1]], adjoining):
        np.testing.assert_allclose(unit(step), unit(tangent), atol=1e-9)
    curvature_trace = Curve(np.diff(wall.points[:,1], n=2)[:,None])
    assert np.max(curvature_trace.trace(np.linspace(0, 1, 2001))) < 0
    return wall


def build_quarter_section(row, section_index, suction_ordinates, pressure_ordinates):
    previous, _ = build_geometry(row, TRIAL_PARAMETERS[section_index])
    upper = fit_wall(previous[0].points, previous[1].points, suction_ordinates)
    pressure = previous[4].reverse().points
    lower = fit_wall(pressure, pressure, pressure_ordinates)
    return [upper, *previous[2:4], lower.reverse(), *previous[5:]], previous


def render_section(section_index, title, diameter, center_offset, suction_ordinates,
                   pressure_ordinates, stem):
    sections, _, _ = sections_for_axial_case()
    row = sections[3+section_index]["row"]
    pitch, width = row["pitch_mm"], row["ba_mm"]
    curves, previous = build_quarter_section(row, section_index, suction_ordinates, pressure_ordinates)
    old = measure(row, previous)
    upper, lower = curves[0], curves[3].reverse()

    outline = trace(curves, 3000)
    profile = Polygon(outline)
    adjacent = translate(profile, yoff=pitch)
    assert profile.is_valid and not profile.intersects(adjacent)
    gap = profile.distance(adjacent)
    np.testing.assert_allclose(gap, old["gap"], atol=1e-4, rtol=0)
    np.testing.assert_allclose(profile.bounds[2]-profile.bounds[0], width, atol=1e-8)
    gap_ends = np.array([p.coords[0] for p in nearest_points(profile, adjacent)])
    fraction = X_FRACTION if section_index == 1 else .25
    x = fraction*width
    center = Point(x, center_offset)
    radius = diameter/2
    assert profile.covers(center)
    np.testing.assert_allclose(center.distance(profile.boundary), radius, atol=1e-6, rtol=0)
    contact = []
    for wall in (upper, lower):
        line = LineString(wall.trace(np.linspace(0, 1, 5001)))
        point = nearest_points(center, line)[1]
        np.testing.assert_allclose(center.distance(point), radius, atol=1e-6, rtol=0)
        contact.append(point.coords[0])
    mic = maximum_inscribed_circle(profile, tolerance=1e-5)
    print(f"width={width:.6f}; x={x:.6f}; gap={gap:.6f}; area={profile.area:.5f}; "
          f"Dmax={2*mic.length:.6f}; contacts={contact}")

    fig, ax = plt.subplots(figsize=(7.8, 6), layout="constrained")
    fig.suptitle(f"РК СТ · {title}", fontsize=17)
    ax.set_title(f"Центр окружности на {fraction:.0%} осевой ширины от входа", fontsize=10)
    ax.plot(*view(adjacent.exterior.coords).T, lw=1.5, color="#1e293b")
    ax.plot(*view(old["polygon"].exterior.coords).T, "--", lw=1.2,
            color="#a6a6a6", label="Прежний контур")
    ax.plot(*view(profile.exterior.coords).T, lw=1.7, color="#1e293b", label="Новые обводы")
    ax.axhline(-x, color="#285dba", lw=.9, linestyle=":", alpha=.65)
    ax.add_patch(Circle(view(center.coords[0]), radius, fc="none", ec="#285dba", lw=1.4))
    ax.scatter(*view([center.coords[0], *contact]).T, color="#285dba", s=14, zorder=5)
    dimensions = f"Ø{diameter:.2f} мм\ny = {x:.2f} мм".replace(".", ",")
    ax.annotate(dimensions, xy=view(center.coords[0]), xytext=(3.25, -1.45),
                fontsize=10, color="#285dba",
                arrowprops=dict(arrowstyle="-", color="#285dba"))
    ax.plot(*view(gap_ends).T, color="#228268", lw=1.7,
            label=f"Горло {gap:.3f} мм".replace(".", ","))
    ax.set_aspect("equal")
    ax.set_ylim(-width-.35, .4)
    ax.axis("off")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, -.11), ncols=3, frameon=False, fontsize=9)
    output = Path(__file__).with_name(stem)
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
    model.add_circle(view(center.coords[0]), radius, dxfattribs={"layer": "CIRCLE"})
    for point in contact:
        model.add_point(view(point), dxfattribs={"layer": "CONTACT"})
    model.add_line(*view(gap_ends), dxfattribs={"layer": "THROAT"})
    zoom.extents(model)
    cad.saveas(output.with_suffix(".dxf"))
    read_verified_dxf(output.with_suffix(".dxf"), expected)


def main():
    render_section(1, "среднее сечение", DIAMETER, CENTER_OFFSET, SUCTION, PRESSURE, STEM)


if __name__ == "__main__":
    main()
