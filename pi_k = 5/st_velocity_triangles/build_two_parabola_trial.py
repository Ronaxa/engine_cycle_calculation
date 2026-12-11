"""Trial rotor cascade following the construction in https://github.com/mikiway902/Turbinis-Curs."""

from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from shapely import maximum_inscribed_circle
from shapely.affinity import translate
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points

from build_sheet_46900 import add_contour, read_verified_dxf
from build_sheet_axial import sections_for_axial_case
from profiles import Arc, Curve, cross, normal, tangent, trace, unit

# Exit offset, incidence, inlet wedge, exit deviation, exit wedge,
# location of the pressure-side construction point, normal thickness, nose radius.
TRIAL_PARAMETERS = (
    (-4.8218816075, 14.988498402, 37.985206505, -5.681980889,
     .340263028, .193254361, 1.979869468, .396478876),
    (-7.0399591218, 5.324780626, 43.679722498, -6.240937011,
     3.910173708, .155607335, 1.771591845, .423524990),
    (-8.2965629062, -7.735643380, 27.021054341, -.161959237,
     5.924577463, .336518837, 1.032034266, .441337862),
)
STEM = "ST_53272_Z48_two_parabolas_trial"


def parabola(start, end, tangent_in, tangent_out):
    lengths = np.linalg.solve(np.column_stack((tangent_in, tangent_out)), end-start)
    assert min(lengths) > 0
    return Curve(np.array([start, start+lengths[0]*tangent_in, end]))


def build_geometry(row, parameters):
    offset, incidence, inlet_wedge, deviation, outlet_wedge, station, thickness, nose = parameters
    tail = row["diameter_te_mm"]/2
    inlet_center = np.array([nose, 0.])
    outlet_center = np.array([row["ba_mm"]-tail, offset])
    inlet_angle = 90-row["beta1"]-incidence
    outlet_angle = row["beta2"]-deviation-90
    angles = np.array([inlet_angle+inlet_wedge, inlet_angle,
                       outlet_angle-outlet_wedge, outlet_angle])
    assert np.max(np.abs(angles)) < 90
    front, inlet, rear, outlet = map(tangent, angles)
    suction_start = inlet_center+nose*normal(front)
    pressure_start = inlet_center-nose*normal(inlet)
    suction_end = outlet_center+tail*normal(rear)
    pressure_end = outlet_center-tail*normal(outlet)
    pressure = parabola(pressure_start, pressure_end, inlet, outlet)
    wall = pressure.trace(np.array([station]))[0]
    direction = unit(Curve(np.diff(pressure.points, axis=0)).trace(np.array([station]))[0])
    join = wall+thickness*normal(direction)
    suction_front = parabola(suction_start, join, front, direction)
    suction_tail = parabola(join, suction_end, direction, rear)

    for side in (pressure, suction_front, suction_tail):
        steps = np.diff(side.points, axis=0)
        assert np.min(steps[:, 0]) > 0 and cross(*steps) < 0

    def arc(center, radius, start, end):
        return Arc(center, radius, *np.deg2rad([start, end]))

    return [suction_front, suction_tail,
            arc(outlet_center, tail, angles[2]+90, 0),
            arc(outlet_center, tail, 0, angles[3]-90),
            pressure.reverse(),
            arc(inlet_center, nose, angles[1]-90, -180),
            arc(inlet_center, nose, -180, angles[0]-270)], np.array([wall, join])


def measure(row, curves, *, verify_design_gap=True):
    outline = trace(curves, 2000)
    profile = Polygon(outline)
    adjacent = translate(profile, yoff=row["pitch_mm"])
    assert profile.is_valid and not profile.intersects(adjacent)
    gap = profile.distance(adjacent)
    ends = np.array([p.coords[0] for p in nearest_points(profile, adjacent)])
    if verify_design_gap:
        np.testing.assert_allclose(gap, row["target_gap_mm"], atol=.001, rtol=0)
        assert max(ends[:, 0]) >= .9*row["ba_mm"]
    disk = maximum_inscribed_circle(profile, tolerance=1e-5)
    overlap = np.ptp(outline[:, 1])-row["pitch_mm"]
    assert overlap > 0
    splitting = np.linspace(0, 1, 1001)
    suction = LineString(np.concatenate([c.trace(splitting) for c in [curves[-1], *curves[:3]]]))
    pressure = LineString(np.concatenate([c.trace(splitting) for c in curves[3:-1]]))
    lo, hi = profile.bounds[1::2]
    centers = []
    for x in np.linspace(curves[-1].center[0], curves[2].center[0], 102)[1:-1]:
        cut = profile.intersection(LineString([(x, lo-1), (x, hi+1)]))
        low, high = cut.bounds[1::2]
        def difference(y):
            point = Point(x, y)
            return suction.distance(point)-pressure.distance(point)
        centers.append([x, brentq(difference, low, high)])
    return dict(polygon=profile, adjacent=adjacent, gap=gap, ends=ends, overlap=overlap,
                diameter=2*disk.length, center=np.array(disk.coords[0]), camber=np.array(centers))


def serialize(curves):
    return [dict(type="bezier", points_mm=c.points.tolist()) if isinstance(c, Curve)
            else dict(type="arc", center_mm=c.center.tolist(), radius_mm=c.radius,
                      start_rad=c.start, end_rad=c.end) for c in curves]


def main():
    import ezdxf
    from ezdxf import zoom
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    baseline, _, _ = sections_for_axial_case()
    cad = ezdxf.new("R2010", units=4)
    model = cad.modelspace()
    for name in ("PROFILE", "CAMBER", "THICKNESS", "THROAT"):
        cad.layers.new(name)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5), layout="constrained")
    fig.suptitle("РК СТ · 53 272 об/мин · 48 лопаток · параболическое построение")
    expected = []
    summaries = []
    for i, (ax, reference, params) in enumerate(zip(axes, baseline[3:], TRIAL_PARAMETERS)):
        row = reference["row"]
        curves, construction = build_geometry(row, params)
        measured = measure(row, curves)
        diameter = measured["diameter"]
        title = row["section"]
        area = measured["polygon"].area
        summaries.append((np.hypot(row["ba_mm"], params[0]), diameter, area))
        print(title, f"F={area:.4f}, cmax={diameter:.4f}, a={measured['gap']:.6f}, "
              f"overlap={measured['overlap']:.4f}, x_max={measured['center'][0]:.4f}")
        if i == 0:
            x = .265*row["ba_mm"]
            polygon = measured["polygon"]
            low, high = polygon.bounds[1::2]
            local = polygon.intersection(LineString([(x, low-1), (x, high+1)]))
            fit = minimize_scalar(lambda y: -Point(x, y).distance(polygon.boundary),
                                  bounds=local.bounds[1::2], method="bounded")
            print(f"Root circle at x/b_a=0.265: {-2*fit.fun:.4f} mm")

        def visual(points):
            axial, circumferential = np.asarray(points).T
            return np.stack((-circumferential, -axial), axis=-1)

        for polygon in (measured["polygon"], measured["adjacent"]):
            ax.plot(*visual(polygon.exterior.coords).T, color="#1e293b", lw=1.5)
        ax.plot(*visual(measured["camber"]).T, color="#285dba", linestyle="--", lw=1.2)
        ax.add_patch(Circle(visual(measured["center"]), diameter/2, fill=False, ec="#285dba", lw=1.2))
        ax.plot(*visual(construction).T, color="#ae6b1c", lw=1.1, linestyle=":")
        ax.plot(*visual(measured["ends"]).T, color="#228268", lw=1.5)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.axis("off")
        metrics = f"cₘₐₓ = {diameter:.2f} мм   a = {measured['gap']:.3f} мм\nF = {area:.2f} мм²"
        ax.text(.5, -.04, metrics.replace(".", ","), transform=ax.transAxes,
                ha="center", va="top")

        def drawing(points, shift=0.):
            return visual(np.asarray(points)+[0., shift])+[35*i, 0.]

        section = dict(curves=serialize(curves))
        for shift in (0., row["pitch_mm"]):
            expected.extend(add_contour(model, section, lambda pts: drawing(pts, shift), -1, "PROFILE"))
        model.add_lwpolyline(drawing(measured["camber"]), dxfattribs={"layer": "CAMBER"})
        model.add_circle(drawing(measured["center"]), diameter/2, dxfattribs={"layer": "THICKNESS"})
        model.add_line(*drawing(measured["ends"]), dxfattribs={"layer": "THROAT"})

    assert np.all(np.diff(np.array(summaries), axis=0) < 0)
    span = max(right-left for left, right in (ax.get_xlim() for ax in axes))
    for ax in axes:
        center = np.mean(ax.get_xlim())
        ax.set_xlim(center-span/2, center+span/2)
        ax.set_ylim(-12.4, .45)
    fig.supxlabel("Синий — средняя линия и максимальная вписанная окружность  ·  "
                  "Охра — заданный отрезок толщины  ·  Зелёный — горло", fontsize=9)
    zoom.extents(model)
    output = Path(__file__).with_name(STEM)
    cad.saveas(output.with_suffix(".dxf"))
    read_verified_dxf(output.with_suffix(".dxf"), expected)
    fig.savefig(output.with_suffix(".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
