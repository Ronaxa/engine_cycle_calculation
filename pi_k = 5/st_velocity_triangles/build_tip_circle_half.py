"""Tip-only revision with the 1.25 mm circle at mid-width and the textbook nose."""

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
from build_mid_circle_quarter import build_quarter_section, view
from build_textbook_leading_edges import NOSE_BLEND_END, RADIUS_FACTOR, resize_nose
from build_tip_circle_quarter import PRESSURE as PREVIOUS_PRESSURE, SUCTION as PREVIOUS_SUCTION
from build_two_parabola_trial import serialize
from profiles import Curve, trace

DIAMETER = 1.25
CENTER_OFFSET = -.433360325903488
SUCTION = (
    .182727221845078, 2.028296176720657, 2.076145670486491, -1.649828722312243,
    5.811472709674680, -1.729046276182386, -.133299405591188, -.319292287409904,
    -3.042945831658711, -4.916928406956952, -8.235250718906721,
)
PRESSURE = (
    -.345295403323144, .231091257158573, .040792883516553, 2.041149078228153,
    -1.490997801947802, -3.920699586128184, 2.304720590297832, -4.946035230061780,
    -4.430373908728011, -6.406177846512253, -8.382564331805384,
)
STEM = "ST_53272_Z48_tip_circle_50pct"


def build_tip_half(row):
    curves, _ = build_quarter_section(row, 2, SUCTION, PRESSURE)
    return resize_nose(curves, RADIUS_FACTOR*row["ba_mm"], (.90, 2.10))


def main():
    references, _, _ = sections_for_axial_case()
    row = references[5]["row"]
    pitch, width = row["pitch_mm"], row["ba_mm"]
    nose_radius = RADIUS_FACTOR*width
    previous, _ = build_quarter_section(row, 2, PREVIOUS_SUCTION, PREVIOUS_PRESSURE)
    previous = resize_nose(previous, nose_radius, NOSE_BLEND_END[2])
    old_shape = Polygon(trace(previous, 3000))
    old_gap = old_shape.distance(translate(old_shape, yoff=pitch))

    curves = build_tip_half(row)
    profile = Polygon(trace(curves, 3000))
    neighbor = translate(profile, yoff=pitch)
    gap = profile.distance(neighbor)
    assert profile.is_valid and not profile.intersects(neighbor)
    np.testing.assert_allclose(profile.bounds[2]-profile.bounds[0], width, atol=1e-8)
    np.testing.assert_allclose(gap, old_gap, atol=1e-4, rtol=0)
    gap_ends = np.array([p.coords[0] for p in nearest_points(profile, neighbor)])
    center = Point(width/2, CENTER_OFFSET)
    assert profile.covers(center)
    radius = DIAMETER/2
    np.testing.assert_allclose(center.distance(profile.boundary), radius, atol=1e-6, rtol=0)
    contact = []
    for wall in (curves[1], curves[4]):
        assert isinstance(wall, Curve)
        point = nearest_points(center, LineString(wall.trace(np.linspace(0, 1, 5001))))[1]
        np.testing.assert_allclose(center.distance(point), radius, atol=1e-6, rtol=0)
        contact.append(point.coords[0])
    mic = maximum_inscribed_circle(profile, tolerance=1e-5)
    print(f"width={width:.6f}; nose_D={2*nose_radius:.6f}; station={center.x:.6f}; "
          f"D={2*center.distance(profile.boundary):.6f}; Dmax={2*mic.length:.6f}; "
          f"gap={gap:.6f}; old_gap={old_gap:.6f}; area={profile.area:.6f}")

    fig, ax = plt.subplots(figsize=(7.8, 5.7), layout="constrained")
    fig.suptitle("РК СТ · периферийное сечение", fontsize=17)
    ax.set_title("Центр окружности на 50% осевой ширины от входа", fontsize=10)
    ax.plot(*view(neighbor.exterior.coords).T, lw=1.5, color="#1e293b")
    ax.plot(*view(old_shape.exterior.coords).T, "--", lw=1.2,
            color="#a6a6a6", label="Прежний контур")
    ax.plot(*view(profile.exterior.coords).T, lw=1.7, color="#1e293b", label="Новые обводы")
    ax.axhline(-center.x, color="#285dba", lw=.9, linestyle=":", alpha=.65)
    ax.add_patch(Circle(view(center.coords[0]), radius, fc="none", ec="#285dba", lw=1.4))
    ax.scatter(*view([center.coords[0], *contact]).T, color="#285dba", s=14, zorder=5)
    ax.annotate("Ø1,25 мм\nx = 4,22 мм", xy=view(center.coords[0]), xytext=(3.25, -2.35),
                fontsize=10, color="#285dba", arrowprops=dict(arrowstyle="-", color="#285dba"))
    ax.plot(*view(gap_ends).T, color="#228268", lw=1.7,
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
    model.add_circle(view(center.coords[0]), radius, dxfattribs={"layer": "CIRCLE"})
    for point in contact:
        model.add_point(view(point), dxfattribs={"layer": "CONTACT"})
    model.add_line(*view(gap_ends), dxfattribs={"layer": "THROAT"})
    zoom.extents(model)
    cad.saveas(output.with_suffix(".dxf"))
    read_verified_dxf(output.with_suffix(".dxf"), expected)


if __name__ == "__main__":
    main()
