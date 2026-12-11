"""Comparison of the original and more curved root sections of the power turbine."""

from pathlib import Path

import ezdxf
from ezdxf import zoom
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from scipy.optimize import minimize_scalar
from shapely.geometry import LineString, Point

from build_sheet_46900 import add_contour, read_verified_dxf
from build_sheet_axial import sections_for_axial_case
from build_two_parabola_trial import TRIAL_PARAMETERS, build_geometry, measure, serialize

# Exit offset, inlet incidence, inlet wedge, exit deviation, exit wedge,
# location of the pressure-side construction point, normal thickness, nose radius.
MORE_CURVED = (
    -3.7079565921, -11.0348829211, 4.1598137674, .0134793214,
    .2578730133, .3562888926, 1.9616983377, .3322468747,
)
STEM = "ST_53272_Z48_root_more_curved"


def station_diameter(polygon, axial):
    low, high = polygon.bounds[1::2]
    segment = polygon.intersection(LineString([(axial, low-1), (axial, high+1)]))
    optimum = minimize_scalar(lambda y: -Point(axial, y).distance(polygon.boundary),
                              bounds=segment.bounds[1::2], method="bounded")
    return -2*optimum.fun


def main():
    reference, _, _ = sections_for_axial_case()
    row = reference[3]["row"]
    width = row["ba_mm"]
    old_curves, _ = build_geometry(row, TRIAL_PARAMETERS[0])
    new_curves, _ = build_geometry(row, MORE_CURVED)
    old = measure(row, old_curves)
    new = measure(row, new_curves, verify_design_gap=False)
    doc = ezdxf.new("R2010", units=4)
    model = doc.modelspace()
    for name in ("PROFILE", "CAMBER", "THICKNESS", "THROAT"):
        doc.layers.new(name)
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 6), layout="constrained",
                             sharex=True, sharey=True)
    fig.suptitle("РК СТ · корневое сечение · 53 272 об/мин · Z = 48")

    def view(points):
        x, y = np.asarray(points).T
        return np.stack([-y, -x], axis=-1)

    m = []
    for ax, title, profiles, curves, parameters in (
        (axes[0], "Предыдущий профиль", old, old_curves, TRIAL_PARAMETERS[0]),
        (axes[1], "Профиль с усиленным изгибом", new, new_curves, MORE_CURVED),
    ):
        for polygon in (profiles["polygon"], profiles["adjacent"]):
            ax.plot(*view(polygon.exterior.coords).T, color="#1e293b", lw=1.6)
        camber = profiles["camber"]
        chord = np.array([[0., 0.], [width, parameters[0]]])
        ax.plot(*view(chord).T, color="#a6a6a6", linewidth=.9)
        ax.plot(*view(camber).T, "--", color="#285dba", lw=1.3, label="Средняя линия")
        radius = profiles["diameter"]/2
        ax.add_patch(Circle(view(profiles["center"]), radius, fill=False, ec="#285dba"))
        ax.plot(*view(profiles["ends"]).T, color="#228268", lw=1.55)
        half = np.array([width/2, np.interp(width/2, *camber.T)])
        vector = chord[1]-chord[0]
        foot = (half @ vector)/(vector @ vector)*vector
        sag = np.linalg.norm(half-foot)
        ax.plot(*view([half, foot]).T, color="#a26317", lw=1.6)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.axis("off")
        local = station_diameter(profiles["polygon"], .265*width)
        value = f"Прогиб в середине: {sag:.2f} мм   Горло: {profiles['gap']:.3f} мм\n" \
                f"cₘₐₓ = {2*radius:.2f} мм   Ø на 26,5% осевой ширины: {local:.2f} мм"
        ax.text(.5, -.035, value.replace(".", ","), transform=ax.transAxes,
                ha="center", va="top", fontsize=9.5)
        m.append(sag)
        print(f"{title}: прогиб {sag:.4f}, F {profiles['polygon'].area:.4f}, "
              f"cmax {2*radius:.4f}, c_local {local:.4f}, горло {profiles['gap']:.6f}, "
              f"перекрытие {profiles['overlap']:.4f}, угол по горлу "
              f"{np.degrees(np.arcsin(profiles['gap']/row['pitch_mm'])):.3f}°")
    assert m[1] > m[0]
    for ax in axes:
        ax.set_ylim(-12.4, .45)
    fig.supxlabel("Синяя пунктирная — средняя линия  ·  охра — прогиб относительно хорды  ·  "
                  "зелёная — минимальное горло", fontsize=9)
    expected = []
    for offset in (0., row["pitch_mm"]):
        expected.extend(add_contour(model, dict(curves=serialize(new_curves)),
                                    lambda pts: view(np.asarray(pts)+[0., offset]), -1, "PROFILE"))
    model.add_lwpolyline(view(new["camber"]), dxfattribs={"layer": "CAMBER"})
    model.add_circle(view(new["center"]), new["diameter"]/2, dxfattribs={"layer": "THICKNESS"})
    model.add_line(*view(new["ends"]), dxfattribs={"layer": "THROAT"})
    zoom.extents(model)
    path = Path(__file__).with_name(STEM)
    doc.saveas(path.with_suffix(".dxf"))
    read_verified_dxf(path.with_suffix(".dxf"), expected)
    fig.savefig(path.with_suffix(".png"), dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
