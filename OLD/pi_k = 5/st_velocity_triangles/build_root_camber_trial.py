"""Build the power-turbine root sketch from a local camber line and circle envelope."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from scipy.interpolate import BPoly, CubicSpline, PchipInterpolator
from shapely import maximum_inscribed_circle
from shapely.affinity import translate
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points

from build_sheet_axial import sections_for_axial_case
from build_sheet_46900 import sample_curve

STATION = 0.265
# Camber ordinates and generating radii in mm. The target circle is at STATION.
CAMBER_ORDINATES = (0.68955134, 0.72257081, 0.66449092, 0.30863509, -0.17)
DESIGN_RADIUS = 0.97403873


def root_envelope(root):
    row = root["row"]
    station = STATION * row["ba_mm"]
    camber = CubicSpline(
        [1.2, 2.1, station, 4.2, 5.25], CAMBER_ORDINATES,
        bc_type=((1, 0.25), (1, -0.38)),
    )
    radius = BPoly.from_derivatives(
        [1.2, station, 4.2, 5.25],
        [[0.66273386, 0.23, 0], [DESIGN_RADIUS, 0, -0.20],
         [0.63197129, -0.30, 0], [0.51961799, -0.17993634, 0]],
    )

    x = np.sort(np.unique(np.r_[np.linspace(1.2, 5.25, 1801), station]))
    centers = np.column_stack((x, camber(x)))
    slope = camber(x, 1)
    speed = np.hypot(1, slope)
    tangent = np.column_stack((1 / speed, slope / speed))
    normal = np.column_stack((-slope / speed, 1 / speed))
    radius_gradient = radius(x, 1) / speed
    assert np.max(np.abs(radius_gradient)) < 1

    # An envelope contact has radial unit vector n with n·t = -dr/ds.
    tangential = -radius_gradient[:, None] * tangent
    transverse = np.sqrt(1 - radius_gradient**2)[:, None] * normal
    curves = [sample_curve(curve, np.linspace(0, 1, 2001)) for curve in root["curves"]]
    suction = np.concatenate((curves[0], curves[1][1:]))
    pressure = curves[4][::-1]
    sides = []
    start, end = 2.37, 3.92
    for direction, original in ((1, suction), (-1, pressure)):
        envelope = centers + radius(x)[:, None] * (tangential + direction * transverse)
        assert np.all(np.diff(envelope[:, 0]) > 0)
        inside = envelope[(envelope[:, 0] > start) & (envelope[:, 0] < end), 0]
        axial = np.sort(np.unique(np.r_[np.linspace(start, end, 1001), inside]))
        base_y = PchipInterpolator(*original.T)(axial)
        new_y = PchipInterpolator(*envelope.T)(axial)
        blend = np.clip(np.minimum((axial - start) / 0.41, (end - axial) / 0.39), 0, 1)
        weight = blend**3 * (10 + blend * (-15 + 6 * blend))
        sides.append(np.vstack((original[original[:, 0] < start],
                                np.column_stack((axial, base_y + weight * (new_y - base_y))),
                                original[original[:, 0] > end])))

    poly = Polygon(np.concatenate((sides[0], *curves[2:4], sides[1][::-1], *curves[5:])))
    assert poly.is_valid
    center = Point(station, camber(station))
    assert poly.covers(center)
    contacts = [nearest_points(center, LineString(side))[1] for side in sides]
    radii = [center.distance(contact) for contact in contacts]
    assert abs(radii[0] - radii[1]) < 0.003
    return poly, center, contacts, centers


def main():
    sections, _, _ = sections_for_axial_case()
    root = sections[3]
    row = root["row"]
    profile, center, tangent_points, centers = root_envelope(root)
    pitch = row["pitch_mm"]
    width = row["ba_mm"]
    adjacent = translate(profile, yoff=pitch)
    throat = profile.distance(adjacent)
    gap_contacts = nearest_points(profile, adjacent)
    diameter = 2 * center.distance(profile.boundary)
    max_diameter = 2 * maximum_inscribed_circle(profile, tolerance=1e-5).length
    overlap = profile.bounds[3] - profile.bounds[1] - pitch
    np.testing.assert_allclose(profile.bounds[2] - profile.bounds[0], width, atol=1e-4)
    assert overlap > 0.20 and diameter > row["display_circle_diameter_mm"]
    assert row["max_thickness_mm"] > max_diameter > sections[4]["row"]["max_thickness_mm"]

    def plot_xy(points):
        axial, circumferential = np.asarray(points).T
        return -circumferential, axial

    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    for polygon in (profile, adjacent):
        ax.plot(*plot_xy(polygon.exterior.coords), color="#182133", lw=1.6)
    shown = centers[(centers[:, 0] >= 1.55) & (centers[:, 0] <= 4.3)]
    ax.plot(*plot_xy(shown), "--", color="#285dba", lw=1.3, label="Средняя линия участка")
    circle_xy = plot_xy(center.coords[0])
    ax.add_patch(Circle(circle_xy, diameter / 2, ec="#285dba", fc="#2869bb18", lw=1.4))
    ax.scatter(*plot_xy([center.coords[0], *(point.coords[0] for point in tangent_points)]),
               color="#285dba", s=15, zorder=5)
    ax.axhline(circle_xy[1], color="#285dba", lw=0.8, alpha=0.4, linestyle=":")
    ax.annotate(f"x/bₐ = {STATION:.3f}\n⌀{diameter:.2f} мм".replace(".", ","),
                xy=circle_xy, xytext=(3.45, 1.8), color="#285dba",
                arrowprops=dict(arrowstyle="-", color="#285dba"))
    ax.plot(*plot_xy([point.coords[0] for point in gap_contacts]),
            color="#287961", lw=1.8, label=f"Минимальный зазор {throat:.3f} мм".replace(".", ","))
    ax.set(title="Втулочное сечение РК СТ · построение от средней линии",
           xlabel="Окружное направление, мм", ylabel="Осевая координата от входа, мм",
           aspect="equal")
    ax.invert_yaxis()
    ax.grid(alpha=0.20)
    ax.legend(loc="lower left")
    output = Path(__file__).with_name("ST_root_camber_circle_trial.png")
    fig.savefig(output, dpi=185)
    plt.close(fig)
    print(f"F={profile.area:.4f}; circle={diameter:.4f}; cmax={max_diameter:.4f}; "
          f"a={throat:.6f}; overlap={overlap:.5f}; center={list(center.coords[0])}; "
          f"contacts={[list(p.coords[0]) for p in tangent_points]}")
    print(output)


if __name__ == "__main__":
    main()
