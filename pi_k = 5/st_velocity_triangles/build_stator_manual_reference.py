"""Stator reference profiles reconstructed from the user's manual drawing."""

from pathlib import Path

import ezdxf
from ezdxf import zoom
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from shapely.affinity import translate
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points

from build_sheet_46900 import add_contour, read_verified_dxf
from build_sheet_axial import sections_for_axial_case
from build_two_parabola_trial import serialize
from profiles import Arc, Curve, normal, tangent, trace

# Axial widths read from the drawing; circumferential offsets, tangents and
# handle lengths fitted to the visible profiles, in the local cascade frame.
WIDTHS = (9.80, 12.65, 15.51)
SHAPES = (
    (-8.78342017, 1.82541478, -48., -69.40101088, -63.18769847,
     .06, .51647256, .06, .49720343),
    (-11.43870427, 0., -48., -69.40511903, -63.32383280,
     .06, .49229433, .06, .37663797),
    (-12.89377133, 0., -48., -63.77854935, -57.67732707,
     .06, .57111736, .06, .44042710),
)
STEM = "ST_53272_SA_manual_reference"


def profile_curves(width, parameters, leading_radius, trailing_radius):
    offset, upper_in, lower_in, upper_out, lower_out, *handles = parameters
    center_in = np.array([leading_radius, 0.])
    center_out = np.array([width-trailing_radius, offset])
    walls = []
    for side, inlet, outlet, first, last in (
        (1, upper_in, upper_out, *handles[:2]),
        (-1, lower_in, lower_out, *handles[2:]),
    ):
        t1, t2 = tangent(inlet), tangent(outlet)
        start = center_in+side*leading_radius*normal(t1)
        end = center_out+side*trailing_radius*normal(t2)
        dx = end[0]-start[0]
        controls = [start, start+dx*first*t1/t1[0], end-dx*last*t2/t2[0], end]
        assert np.min(np.diff(np.asarray(controls)[:, 0])) > 0
        walls.append(Curve(np.asarray(controls)))

    def arc(center, radius, start, end):
        return Arc(center, radius, *np.deg2rad([start, end]))

    return [walls[0],
            arc(center_out, trailing_radius, upper_out+90, 0),
            arc(center_out, trailing_radius, 0, lower_out-90),
            walls[1].reverse(),
            arc(center_in, leading_radius, lower_in-90, -180),
            arc(center_in, leading_radius, -180, upper_in-270)]


def mean_line(curves, outline):
    t = np.linspace(0, 1, 1501)
    walls = [[curves[-1], *curves[:2]], curves[2:-1]]
    curves_by_side = [LineString(np.concatenate([c.trace(t) for c in wall])) for wall in walls]
    ymin, ymax = outline.bounds[1::2]
    stations = np.linspace(curves[-1].center[0], curves[1].center[0], 102)[1:-1]
    result = []
    for x in stations:
        cut = outline.intersection(LineString([(x, ymin-1), (x, ymax+1)]))
        low, high = cut.bounds[1::2]
        def difference(y):
            p = Point(x, y)
            return curves_by_side[0].distance(p)-curves_by_side[1].distance(p)
        result.append((x, brentq(difference, low, high)))
    return np.asarray(result)


def main():
    sections, _, _ = sections_for_axial_case()
    cad = ezdxf.new("R2010", units=4)
    model = cad.modelspace()
    for layer in ("PROFILE", "CAMBER", "THROAT"):
        cad.layers.new(layer)
    expected = []
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 5.2), layout="constrained", sharey=True)
    titles = ("Корневое", "Среднее", "Периферийное")
    fig.suptitle("Сопловой аппарат СТ · сечения по ручному чертежу", fontsize=17)
    for i, (ax, title, width, parameters, base) in enumerate(zip(axes, titles, WIDTHS, SHAPES, sections[:3])):
        row = base["row"]
        pitch = row["pitch_mm"]
        curves = profile_curves(width, parameters, row["diameter_le_mm"]/2, row["diameter_te_mm"]/2)
        profile = Polygon(trace(curves, 2400))
        adjacent = translate(profile, yoff=pitch)
        assert profile.is_valid and not profile.intersects(adjacent)
        np.testing.assert_allclose(profile.bounds[2]-profile.bounds[0], width, atol=1e-8)
        ends = np.array([p.coords[0] for p in nearest_points(profile, adjacent)])
        gap = profile.distance(adjacent)
        camber = mean_line(curves, profile)
        np.testing.assert_allclose(np.linalg.norm(ends[1]-ends[0]), gap, atol=1e-8)
        print(f"{title}: ba={width:.2f}; pitch={pitch:.4f}; a={gap:.4f}; "
              f"reference_gap={row['measured_gap_mm']:.4f}; "
              f"alpha_equiv={np.degrees(np.arcsin(gap/pitch)):.2f}; alpha_flow={row['angle_out_deg']:.2f}")

        def view(points, step=0.):
            axial, circ = np.asarray(points).T
            return np.stack((circ+step, -axial), axis=-1)

        for step, polygon in ((0., profile), (pitch, adjacent)):
            ax.plot(*view(polygon.exterior.coords).T, color="#1e293b", lw=1.6)
            ax.plot(*view(camber, step).T, "--", color="#a85d26", lw=1.)
        ax.plot(*view(ends).T, color="#21806a", lw=1.6)
        ax.scatter(*view(ends).T, color="#21806a", s=9, zorder=5)
        ax.set_title(title, fontsize=12)
        ax.set(aspect="equal", ylim=(-16.05,.6))
        ax.axis("off")
        values = f"bₐ = {width:.2f} мм   t = {pitch:.2f} мм\nГорло {gap:.2f} мм"
        ax.text(.5, -.03, values.replace(".", ","), transform=ax.transAxes,
                ha="center", va="top", fontsize=9.5)

        def transform(points, step=0.):
            return view(points, step)+[40*i, 0.]

        for step in (0., pitch):
            expected.extend(add_contour(model, dict(curves=serialize(curves)),
                                        lambda pts: transform(pts, step), 1, "PROFILE"))
            model.add_lwpolyline(transform(camber, step), dxfattribs={"layer": "CAMBER"})
        model.add_line(*transform(ends), dxfattribs={"layer": "THROAT"})

    span = max(right-left for left, right in (ax.get_xlim() for ax in axes))
    for ax in axes:
        center = np.mean(ax.get_xlim())
        ax.set_xlim(center-span/2, center+span/2)
    fig.supxlabel("Пунктир — средняя линия. Зелёный отрезок — минимальное горло.", fontsize=9.5)
    output = Path(__file__).with_name(STEM)
    fig.savefig(output.with_suffix(".png"), dpi=170, bbox_inches="tight")
    plt.close(fig)
    zoom.extents(model)
    cad.saveas(output.with_suffix(".dxf"))
    read_verified_dxf(output.with_suffix(".dxf"), expected)


if __name__ == "__main__":
    main()
