"""Build the A1 cascade and velocity-triangle sheet for the 46,900 rpm case."""

from argparse import ArgumentParser
from contextlib import chdir, redirect_stdout
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from scipy.optimize import brentq
from shapely import maximum_inscribed_circle
from shapely.affinity import translate
from shapely.geometry import Polygon
from shapely.ops import nearest_points

HERE = Path(__file__).resolve().parent
DESIGN = HERE.parent
for directory in ("six_sections_updated", "textbook_RK"):
    sys.path.insert(0, str(DESIGN / directory))

from export_dxf import add_contour, read_verified_dxf, sample_curve
from cascade_sheet import rotor_design_step
from probe import build as build_parabolic_profile

from sheet_1 import build_sheet_1, print_sheet_result


STEM = "ST_46900_sheet_1_A1"
TITLES = ("Корневое сечение", "Среднее сечение", "Периферийное сечение")

# Initial mean-line break location and suction/pressure Bezier handles.
# The break is corrected below using the measured minimum gap.
PROFILE_FITS_Z34 = (
    (.42065, (.65860, .50549, .25, .25)),
    (.51576, (.74486, .74486, 2/3, 2/3)),
    (.59003, (.63484, .63484, 2/3, 2/3)),
    (.46457, (.75806, .54537, .57670, .37453)),
    (.29048, (.59260, .50344, .34343, .45638)),
    (.18137, (.55856, .57497, .65901, .65900)),
)


# Keep the mean-line break (and thus the chord) from the 34-blade sections.
# Adjust the suction-side outlet handle to recover the throat at the new pitch.
ROTOR_FITS_Z48 = (
    (.46456991353431176, (.60, .411994, .41, .41)),
    (.2905617574161267, (.582109, .177313, .103123, .123029)),
    (.18138517610038038, (.257348, .307952, .087497, .121108)),
)


def load_velocity_case(*, axial=False):
    notebook = json.loads((HERE / "st_velocity_triangles.ipynb").read_text(encoding="utf-8"))
    namespace = {}
    with chdir(HERE), redirect_stdout(io.StringIO()), patch("IPython.display.display"):
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            if "figure, panels =" in source or "from matplotlib.lines" in source:
                continue
            if "outputs = {}" in source:
                source = source.split("outputs = {}", 1)[0]
            exec(source, namespace)
            if axial and "axial_opt" in namespace:
                frequency_rpm = namespace["axial_opt"][0] * 1000
                assert round(frequency_rpm) == 53272
                mass_flow, _, shaft_power, exit_pressure = namespace["axial_totals"]
                inlet = dict(namespace["axial_in"], pi_k=namespace["state"]["PI_K"],
                             frequency_rpm=frequency_rpm,
                             mass_flow_kg_s=mass_flow, shaft_power_w=shaft_power,
                             exit_pressure_pa=exit_pressure)
                return inlet, namespace["axial_out"]
            if not axial and "lower_cases" in namespace:
                break
    params, inlet, outlet = namespace["lower_cases"]["Углы до 50°"]
    assert round(params[0]*1000) == 46900
    _, _, totals, _ = namespace["variable_speed_trial"](tuple(params[:-1]))
    inlet = dict(inlet, pi_k=namespace["state"]["PI_K"], frequency_rpm=params[0]*1000,
                 mass_flow_kg_s=totals[0], shaft_power_w=totals[2])
    return inlet, outlet


def build_sections(inlet, outlet, rotor_count):
    previous = json.loads((DESIGN / "six_sections_Z34" / "sections.json").read_text(encoding="utf-8"))
    stator_reference = json.loads((DESIGN / "blade_sections_complete_022" / "sections.json")
                                  .read_text(encoding="utf-8"))["sections"]
    sections = []
    fits = PROFILE_FITS_Z34 if rotor_count == 34 else PROFILE_FITS_Z34[:3] + ROTOR_FITS_Z48
    for i, (q_initial, handles) in enumerate(fits):
        stator = i < 3
        k = i % 3
        ba = previous[i]["row"]["ba_mm"]
        count = 31 if stator else rotor_count
        radius = float(inlet["r1"][k])*1000
        pitch = 2*np.pi*radius/count
        angle_in = float(stator_reference[k]["in_flow"] if stator else inlet["beta1"][k])
        angle_out = float(inlet["alpha1"][k] if stator else outlet["beta2"][k])
        r_le = stator_reference[k]["r_le_mm"] if stator else .035*ba
        r_te = .25
        wedge_in = stator_reference[k]["wedge_in"] if stator else float(
            np.interp(angle_in, [30, 60, 90, 120, 150], [45, 35, 25, 17, 10]))
        wedge_out = stator_reference[k]["wedge_out"] if stator else (2. if k == 0 else 5.)
        target = float(pitch*np.sin(np.deg2rad(angle_out)))
        params = dict(ba=ba, b1=angle_in, b2=angle_out, r1=r_le, r2=r_te,
                      g1=wedge_in, g2=wedge_out, split1=.2, split2=.2)

        def geometry(q, controls):
            geom = build_parabolic_profile(dict(params, M_fraction=q), controls)
            polygon = Polygon(geom["contour"](1200))
            if not polygon.is_valid:
                raise ValueError(f"Несамопростой контур {i+1}")
            return geom, polygon

        def gap_error(q, controls):
            _, poly = geometry(q, controls)
            return poly.distance(translate(poly, yoff=pitch))-target

        if stator or rotor_count == 34:
            q = brentq(lambda value: gap_error(value, handles),
                       q_initial-.012, q_initial+.012, xtol=1e-10)
        else:
            q = q_initial
            handle = brentq(lambda value: gap_error(q, (handles[0], value, *handles[2:])),
                            handles[1]-.015, handles[1]+.015, xtol=1e-10)
            handles = (handles[0], handle, *handles[2:])
        geom, poly = geometry(q, handles)
        neighbor = translate(poly, yoff=pitch)
        assert not poly.intersects(neighbor)
        assert max(contact.x for contact in nearest_points(poly, neighbor)) >= .90*ba
        gap = poly.distance(neighbor)
        np.testing.assert_allclose(gap, target, atol=1e-5)
        effective_angle = np.degrees(np.arcsin(gap/pitch))
        np.testing.assert_allclose(effective_angle, angle_out, atol=.001)
        inscribed = maximum_inscribed_circle(poly, tolerance=1e-5)
        chord = float(np.linalg.norm(geom["A"]))
        stagger = float(np.degrees(np.arcsin(ba/chord)))
        curves = [
            dict(type="bezier", points_mm=geom["s"].tolist()),
            dict(type="arc", center_mm=geom["C2"].tolist(), radius_mm=r_te,
                 start_rad=geom["te_angles"][0], end_rad=geom["te_angles"][1]),
            dict(type="bezier", points_mm=geom["pr"][::-1].tolist()),
            dict(type="arc", center_mm=geom["C1"].tolist(), radius_mm=r_le,
                 start_rad=geom["le_angles"][0], end_rad=geom["le_angles"][1]),
        ]
        row = dict(row="СА" if stator else "РК", section=TITLES[k], count=count,
                   radius_mm=radius, ba_mm=ba, chord_mm=chord, gamma_deg=stagger,
                   pitch_mm=pitch, measured_gap_mm=gap, target_gap_mm=target,
                   diameter_le_mm=2*r_le, diameter_te_mm=2*r_te, angle_in_deg=angle_in,
                   angle_out_deg=angle_out, max_thickness_mm=2*inscribed.length,
                   thickness_center_mm=list(inscribed.coords[0]), area_mm2=poly.area,
                   mean_line_break=q, beta1=angle_in, beta2=angle_out, effective_angle_deg=effective_angle)
        if not stator:
            row["step_opt"] = rotor_design_step(row)
        sections.append(dict(row=row, curves=curves))

    assert np.all(np.diff([s["row"]["chord_mm"] for s in sections[3:]]) < 0)
    assert np.all(np.diff([s["row"]["area_mm2"] for s in sections[3:]]) < 0)
    return sections


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--rotor-count", type=int, choices=(34, 48), default=48)
    cli.add_argument("--wang", action="store_true", help="Build the Z48 Wang rotor profiles.")
    cli.add_argument("--fuller", action="store_true", help="Use the fuller Z48 Wang sections.")
    args = cli.parse_args()
    rotor_count = args.rotor_count
    if (args.wang or args.fuller) and rotor_count != 48:
        cli.error("Wang profiles require --rotor-count 48")
    stem = STEM if rotor_count == 34 else f"{STEM}_Z{rotor_count}"
    inlet, outlet = load_velocity_case()
    sections = build_sections(inlet, outlet, rotor_count)
    if args.wang or args.fuller:
        from wang_46900 import REFINED_PROFILES, ROTOR_SHAPES, rotor_profile
        stem += "_Wang_fuller" if args.fuller else "_Wang"
        profiles = REFINED_PROFILES if args.fuller else tuple(dict(shape=shape) for shape in ROTOR_SHAPES)
        sections[3:] = [rotor_profile(section, outlet_wedge=wedge, **profile)
                        for section, profile, wedge in zip(sections[3:], profiles, (2.,5.,5.))]
        for section in sections[3:]:
            row = section["row"]
            row["step_opt"] = rotor_design_step(row)
            print(f"{row['section']}: перекрытие {row['overlap_mm']:.3f} мм")
        assert np.all(np.diff([s["row"]["chord_mm"] for s in sections[3:]]) < 0)
        assert np.all(np.diff([s["row"]["area_mm2"] for s in sections[3:]]) < 0)
    export_sheet(sections, inlet, outlet, stem)


def sheet_parameters(sections, inlet, outlet, *, rpm=None, note=None):
    point = dict(
        pi_k=inlet["pi_k"], rpm=inlet["frequency_rpm"] if rpm is None else rpm,
        mass_flow_kg_s=inlet["mass_flow_kg_s"], shaft_power_kw=inlet["shaft_power_w"]/1000,
        stator_count=sections[0]["row"]["count"], rotor_count=sections[3]["row"]["count"],
    )
    return dict(operating_point=point, sections=sections, inlet=inlet, outlet=outlet, note=note)


def export_sheet(sections, inlet, outlet, stem, *, rpm=None, rotor_note=None):
    """Keep the original output locations for the calculation scripts."""
    parameters = sheet_parameters(sections, inlet, outlet, rpm=rpm, note=rotor_note)
    result = build_sheet_1(parameters, HERE/f"{stem}.dxf",
                           pdf_path=DESIGN.parent/"output"/"pdf"/f"{stem}.pdf")
    print_sheet_result(result)
    return result


if __name__ == "__main__":
    main()
