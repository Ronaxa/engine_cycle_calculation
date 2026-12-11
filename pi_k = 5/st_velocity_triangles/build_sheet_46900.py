"""Build the A1 cascade and velocity-triangle sheet for the 46,900 rpm case."""

from argparse import ArgumentParser
from contextlib import chdir, redirect_stdout
import io
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
from cascade_sheet import passage_geometry, rotor_design_step
from probe import build as build_parabolic_profile

import ezdxf
from ezdxf import zoom
from ezdxf.addons.drawing import Frontend, RenderContext
from ezdxf.addons.drawing.config import BackgroundPolicy, Configuration
from ezdxf.addons.drawing.matplotlib import MatplotlibBackend
from ezdxf.enums import TextEntityAlignment


STEM = "ST_46900_sheet_1_A1"
PAGE = (841, 594)
PROFILE_SCALE = 5
SPEED_SCALE = 1/5.5
COLUMNS = (156, 423, 690)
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
    with chdir(HERE), redirect_stdout(io.StringIO()):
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
                assert round(namespace["axial_opt"][0]*1000) == 53272
                return namespace["axial_in"], namespace["axial_out"]
            if not axial and "lower_cases" in namespace:
                break
    params, inlet, outlet = namespace["lower_cases"]["Углы до 50°"]
    assert round(params[0]*1000) == 46900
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


def draw_sheet(doc, sections, inlet, outlet, *, rpm=46900, rotor_note=None):
    ms = doc.modelspace()
    doc.styles.new("SheetText", dxfattribs={"font": "arial.ttf"})
    for name, color, weight in (
        ("FRAME", 7, 25), ("LABELS", 7, 18), ("DIMENSIONS", 7, 18),
        ("CONSTRUCTION", 8, 13), ("PASSAGE", 8, 13), ("THROATS", 174, 25),
        ("THICKNESS", 152, 30),
        ("CAMBER", 34, 15),
        ("ABSOLUTE", 152, 25), ("RELATIVE", 174, 25), ("BLADE_SPEED", 7, 18),
    ):
        doc.layers.new(name, dxfattribs={"color": color, "lineweight": weight})

    for name, rgb in (("ABSOLUTE", (10, 78, 136)), ("RELATIVE", (157, 75, 21)),
                      ("THROATS", (0, 100, 88)), ("THICKNESS", (13, 86, 148)),
                      ("CAMBER", (163, 86, 37))):
        doc.layers.get(name).rgb = rgb

    def label(value, point, size=3.0, *, center=False, layer="LABELS"):
        align = TextEntityAlignment.MIDDLE_CENTER if center else TextEntityAlignment.MIDDLE_LEFT
        ms.add_text(value, dxfattribs={"height": size, "style": "SheetText", "layer": layer}
                    ).set_placement(point, align=align)

    def line(a, b, layer="DIMENSIONS"):
        ms.add_line(a, b, dxfattribs={"layer": layer})

    def arrow(a, b, layer, size=2.2):
        a, b = np.asarray(a), np.asarray(b)
        direction = (b-a)/np.linalg.norm(b-a)
        normal = np.array([-direction[1], direction[0]])
        line(a, b, layer)
        for side in (-1, 1):
            line(b, b-size*direction+side*.37*size*normal, layer)

    def dim(a, b, prefix, *, base=None, angle=0, distance=None):
        opts = dict(dimlfac=1/PROFILE_SCALE, dimtxt=3.2, dimasz=2.25, dimexo=1.,
                    dimexe=1.5, dimgap=1.5, dimdec=2, dimtxsty="SheetText")
        attrs = dict(text=f"{prefix} <>", override=opts, dxfattribs={"layer": "DIMENSIONS"})
        if distance is None:
            obj = ms.add_linear_dim(base, a, b, angle=angle, **attrs)
        else:
            obj = ms.add_aligned_dim(a, b, distance, **attrs)
        obj.render()

    def edge_callout(point, offset, diameter):
        elbow = np.asarray(point)+offset
        step = 18 * np.sign(offset[0])
        arrow(elbow, point, "DIMENSIONS", size=1.5)
        line(elbow+[step, 0], elbow)
        label(f"Ø{diameter:.2f}".replace(".", ","), elbow+[min(step, 0)+1, 3.5], 2.85)

    ms.add_lwpolyline([(20,10), (831,10), (831,584), (20,584)], close=True,
                      dxfattribs={"layer": "FRAME"})
    label("Профилирование силовой турбины", (425,570), 7.0, center=True)
    rpm_text = f"{rpm:,}".replace(",", " ")
    label(f"πк = 5  ·  n = {rpm_text} об/мин  ·  Dвт = 103,58 мм  ·  G = 0,7420 кг/с  ·  N = 113,71 кВт",
          (425,554), 3.6, center=True)
    label("Сопловой аппарат  ·  Z = 31", (425,532), 5.2, center=True)
    rotor_count = sections[3]["row"]["count"]
    rotor_row = sections[3]["row"]
    method_name = rotor_row.get("method", "Wang" if "overlap_mm" in rotor_row else "")
    method = f"  ·  {method_name}" if method_name else ""
    label(f"Рабочее колесо  ·  Z = {rotor_count}{method}", (425,347), 5.2, center=True)
    label("Треугольники скоростей РК", (425,167), 4.8, center=True)
    for y in (364, 181, 43):
        line((27,y), (824,y), "FRAME")

    expected = []
    for i, section in enumerate(sections):
        row = section["row"]
        k = i % 3
        stator = i < 3
        manual_stator = stator and "camber_mm" in section
        x, y = COLUMNS[k], 465 if stator else 279
        if not stator:
            y += max(0., row["ba_mm"]-12)*PROFILE_SCALE
        elif manual_stator:
            y += max(0., row["ba_mm"]-11.4)*PROFILE_SCALE
        sign = 1 if stator else -1
        pitch = row["pitch_mm"]
        contour = np.concatenate([sample_curve(c, np.linspace(0,1,1001)) for c in section["curves"]])
        np.testing.assert_allclose(contour[0], contour[-1], atol=1e-8)
        x_extents = sign*np.r_[contour[:,1], contour[:,1]+pitch]*PROFILE_SCALE
        origin = np.array([x-(x_extents.min()+x_extents.max())/2, y])
        left_edge = x_extents.min()+origin[0]

        def transform(points, step=0):
            axial, circ = np.asarray(points).T
            return PROFILE_SCALE*np.stack([sign*(circ+step), -axial], axis=-1)+origin

        for j, step in enumerate((0., pitch)):
            layer = f"PROFILE_{i+1}_{j+1}"
            doc.layers.new(layer, dxfattribs={"color": 7, "lineweight": 35})
            expected.extend(add_contour(ms, section, lambda pts: transform(pts, step), sign, layer))
            if manual_stator:
                ms.add_lwpolyline(transform(section["camber_mm"], step),
                                  dxfattribs={"layer": "CAMBER"})

        if "edge_indices" in section:
            le, te = (section["curves"][j] for j in section["edge_indices"])
        else:
            edges = sorted((c for c in section["curves"] if c["type"] == "arc"),
                           key=lambda c: c["center_mm"][0])
            le, te = edges[0], edges[-1]
        e = np.asarray(le["center_mm"])-[le["radius_mm"], 0]
        a = np.asarray(te["center_mm"])+[te["radius_mm"], 0]
        e1, a1 = transform([e,a])
        e2, a2 = transform([e,a], pitch)
        left_e, right_e = sorted((e1, e2), key=lambda point: point[0])
        for e_ax, a_ax in ((e1,a1), (e2,a2)):
            line(e_ax, a_ax, "CONSTRUCTION")

        circles, contacts, gap = passage_geometry(contour, pitch)
        np.testing.assert_allclose(gap, row["measured_gap_mm"], atol=.01)
        if "circle_contacts_mm" in section:
            circles = circles[-1:]
        height_circles = max(transform(center)[1]+r*PROFILE_SCALE for center,r in circles)
        pitch_y = max(y+15, height_circles+5)
        dim(left_e, right_e, "t =", base=(x,pitch_y))
        dim(e1, a1, "bₐ =", base=(left_edge-9,y), angle=90)
        if stator:
            dim(a2, e2, "b =", distance=-23)
        else:
            dim(e1, a1, "b =", distance=12)

        left_a = min((a1,a2), key=lambda point: point[0])
        edge_callout(left_e, (-11,9), row["diameter_le_mm"])
        edge_callout(left_a, (-11,-8), row["diameter_te_mm"])
        if "parabola_construction" in section:
            poles, center, radius, contact = section["parabola_construction"]
            l, pole, f = transform(poles)
            for u in np.linspace(0, 1, 11):
                line(l + u*(pole-l), pole + u*(f-pole), "CONSTRUCTION")
            for name, point in (("l", l), ("x", pole), ("f", f), ("p", transform(contact))):
                label(name, point + [1.1, 2.8], 2.6, layer="CONSTRUCTION")
            circle_center = transform(center)
            radial = transform(contact) - circle_center
            phase = np.degrees(np.arctan2(radial[1], radial[0]))
            ms.add_arc(circle_center, radius*PROFILE_SCALE, phase-34, phase+34,
                       dxfattribs={"layer": "PASSAGE"})
        elif "circle_contacts_mm" not in section:
            for center, r in circles:
                ms.add_circle(transform(center), r*PROFILE_SCALE, dxfattribs={"layer": "PASSAGE"})
        throat_a, throat_b = transform(contacts)
        line(throat_a, throat_b, "THROATS")
        for contact in (throat_a, throat_b):
            ms.add_circle(contact, .48, dxfattribs={"layer": "THROATS"})
        thickness_layer = "CONSTRUCTION" if stator else "THICKNESS"
        thickness_center = transform(row.get("display_circle_center_mm", row["thickness_center_mm"]))
        circle_diameter = row.get("display_circle_diameter_mm", row["max_thickness_mm"])
        ms.add_circle(thickness_center, circle_diameter*PROFILE_SCALE/2,
                      dxfattribs={"layer": thickness_layer})
        for point in section.get("circle_contacts_mm", ()):
            ms.add_circle(transform(point), .48, dxfattribs={"layer": thickness_layer})
        if not stator:
            for axis in ([1.,0.], [0.,1.]):
                line(thickness_center-axis, thickness_center+axis, thickness_layer)
        if "display_circle_diameter_mm" in row:
            circle_edge = thickness_center + [circle_diameter*PROFILE_SCALE/2, 0.]
            offset = ((25, 9), (24, 11), (14, 35))[k] if rotor_note else (13, 9)
            edge_callout(circle_edge, offset, circle_diameter)

        label(TITLES[k], (x,y+39), 4.1, center=True)
        about_y = 383 if stator else 207
        angle = "α" if stator else "β"
        if manual_stator:
            angles = (f"α1 расч. = {row['angle_out_deg']:.2f}°   ·   "
                      f"α по горлу = {row['effective_angle_deg']:.2f}°")
        else:
            angles = f"{angle}вх = {row['angle_in_deg']:.2f}°   ·   {angle}вых = {row['angle_out_deg']:.2f}°"
        label(f"r = {row['radius_mm']:.2f} мм   ·   ρ = {inlet['reaction'][k]:.3f}   ·   {angles}",
              (x,about_y), 3.25, center=True)
        gap_digits = 3 if rotor_note and not stator else 2
        label(f"a = {row['measured_gap_mm']:.{gap_digits}f} мм   ·   cmax = {row['max_thickness_mm']:.2f} мм   ·   "
              f"γ = {row['gamma_deg']:.1f}°   ·   t/b = {pitch/row['chord_mm']:.3f}" +
              (f"  (опт. {row['step_opt']:.3f})" if not stator else ""),
              (x,about_y-9), 3.25, center=True)

        if "overlap_mm" in row:
            factor = f"   ·   m = {row['throat_factor']:.3f}" if "throat_factor" in row else ""
            label(f"Осевое перекрытие {row['overlap_mm']:.2f} мм   ·   F = {row['area_mm2']:.2f} мм²{factor}",
                  (x, about_y-18), 3.2, center=True)

    for k, x in enumerate(COLUMNS):
        origin = np.array([x+19,141])
        c1 = np.array([inlet["c1u"][k], inlet["c1a"][k]])
        c2 = np.array([outlet["c2u"][k], outlet["c2a"][k]])
        u = np.array([inlet["u1"][k],0.])
        w1, w2 = c1-u, c2-u
        for c, w in ((c1,w1), (c2,w2)):
            c_end = origin-SPEED_SCALE*c
            w_end = origin-SPEED_SCALE*w
            arrow(origin, c_end, "ABSOLUTE")
            arrow(origin, w_end, "RELATIVE")
            arrow(w_end, c_end, "BLADE_SPEED")
        label(f"α1 = {inlet['alpha1'][k]:.2f}°   ·   β1 = {inlet['beta1'][k]:.2f}°   ·   "
              f"β2 = {outlet['beta2'][k]:.2f}°   ·   α2 = {np.degrees(np.arctan2(c2[1],-c2[0])):.2f}°",
              (x,72), 3.15, center=True)
        label(f"c1 = {np.linalg.norm(c1):.0f}   ·   w1 = {np.linalg.norm(w1):.0f}   ·   "
              f"u = {u[0]:.0f}   ·   c2 = {np.linalg.norm(c2):.0f}   ·   w2 = {np.linalg.norm(w2):.0f}",
              (x,62), 3.15, center=True)
        label(f"c1ₐ = {c1[1]:.0f}   ·   c1ᵤ = {c1[0]:.0f}   ·   c2ₐ = {c2[1]:.0f}   ·   c2ᵤ = {c2[0]:.0f}",
              (x,52), 3.15, center=True)

    label("Размеры в мм. Скорости в м/с. Векторы: 5,5 м/с на 1 мм. Профили: 5:1.", (32,35), 3.2)
    if rotor_note:
        label(rotor_note, (32,25), 3.2)
    elif "parabola_construction" in sections[3]:
        label("РК: парабола по трём полюсам, корытце из двух дуг. Горло a = t·sin(β2)/m.",
              (32,25), 3.2)
    else:
        label("Горла согласованы геометрически. Углы металла приняты по углам потока.", (32,25), 3.2)
    label("Вход в СА принят по выходу ТК.", (32,16), 3.0)
    label("c", (430,35), 3.4, layer="ABSOLUTE")
    label("абсолютная", (436,35), 3.0)
    label("w", (486,35), 3.4, layer="RELATIVE")
    label("относительная", (493,35), 3.0)
    label("u", (555,35), 3.4)
    label("окружная", (561,35), 3.0)
    line((624,10), (624,43), "FRAME")
    label("Курсовой проект  ·  Профилирование СТ", (727,33), 3.7, center=True)
    label("Эскиз   /   Формат А1   /   Лист 1", (727,20), 3.4, center=True)
    return expected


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


def export_sheet(sections, inlet, outlet, stem, *, rpm=46900, rotor_note=None):
    doc = ezdxf.new("R2010", units=4)
    doc.header["$MEASUREMENT"] = 1
    expected = draw_sheet(doc, sections, inlet, outlet, rpm=rpm, rotor_note=rotor_note)
    zoom.window(doc.modelspace(), (0,0), PAGE)
    dxf = HERE / f"{stem}.dxf"
    doc.saveas(dxf)
    loaded, error = read_verified_dxf(dxf, expected)
    assert len(loaded.modelspace().query("DIMENSION")) == 18
    assert len({loaded.entitydb[h].dxf.layer for h, _, _ in expected}) == 12

    plt.rcParams["pdf.fonttype"] = 42
    fig = plt.figure(figsize=tuple(value/25.4 for value in PAGE), facecolor="white")
    ax = fig.add_axes([0,0,1,1])
    backend = MatplotlibBackend(ax, adjust_figure=False)
    Frontend(RenderContext(loaded), backend, config=Configuration(
        background_policy=BackgroundPolicy.WHITE)).draw_layout(loaded.modelspace(), finalize=True)
    ax.set(xlim=(0,PAGE[0]), ylim=(0,PAGE[1]), aspect="equal")
    ax.axis("off")
    pdf_folder = DESIGN.parent / "output" / "pdf"
    pdf_folder.mkdir(parents=True, exist_ok=True)
    pdf = pdf_folder / f"{stem}.pdf"
    fig.savefig(pdf)
    plt.close(fig)
    for section in sections:
        row = section["row"]
        print(row["row"], row["section"],
              f"b={row['chord_mm']:.3f}; t={row['pitch_mm']:.3f}; a={row['measured_gap_mm']:.3f}; "
              f"угол выхода={row['effective_angle_deg']:.3f}°; "
              f"cmax={row['max_thickness_mm']:.3f}; t/b={row['pitch_mm']/row['chord_mm']:.3f}")
    print(f"Среднее сечение РК: (t/b)_опт = {sections[4]['row']['step_opt']:.3f}")
    print(f"{dxf} | 12 контуров, 18 размеров, отклонение DXF {error:.2g} мм")
    print(pdf)


if __name__ == "__main__":
    main()
