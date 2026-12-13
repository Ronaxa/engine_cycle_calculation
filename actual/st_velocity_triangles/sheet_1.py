"""Build sheet 1 from calculated sections and velocity triangles."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from shapely import maximum_inscribed_circle
from shapely.affinity import translate
from shapely.geometry import Polygon

SYS_HELPERS = str(Path(__file__).resolve().parents[1] / "six_sections_updated")
if SYS_HELPERS not in sys.path:
    sys.path.insert(0, SYS_HELPERS)

from cascade_sheet import passage_geometry, rotor_design_step
from export_dxf import add_contour, read_verified_dxf, sample_curve

import ezdxf
from ezdxf import zoom
from ezdxf.addons.drawing import Frontend, RenderContext
from ezdxf.addons.drawing.config import BackgroundPolicy, Configuration
from ezdxf.addons.drawing.matplotlib import MatplotlibBackend
from ezdxf.enums import TextEntityAlignment


PAGE = (841, 594)
PROFILE_SCALE = 5
SPEED_SCALE = 1/5.5
COLUMNS = (156, 423, 690)
TITLES = ("Корневое сечение", "Среднее сечение", "Периферийное сечение")

def section_edges(section):
    if "edge_indices" in section:
        return tuple(section["curves"][i] for i in section["edge_indices"])
    edges = sorted((c for c in section["curves"] if c["type"] == "arc"),
                   key=lambda c: c["center_mm"][0])
    if len(edges) < 2:
        raise ValueError("Для построения нужны дуги входной и выходной кромок.")
    return edges[0], edges[-1]


def prepare_sheet(parameters):
    """Derive the geometry labels and triangles from one calculated variant."""
    point = parameters["operating_point"]
    for key in ("pi_k", "rpm", "mass_flow_kg_s", "shaft_power_kw"):
        if not np.isfinite(point[key]) or point[key] <= 0:
            raise ValueError(f"{key} должен быть положительным числом.")
    for key, parity in (("stator_count", 1), ("rotor_count", 0)):
        count = point[key]
        if not isinstance(count, (int, np.integer)) or count < 2 or count % 2 != parity:
            raise ValueError("Число лопаток СА должно быть нечётным, РК — чётным.")

    def components(name, keys):
        data = {key: np.asarray(parameters[name][key], dtype=float) for key in keys}
        if any(values.shape != (3,) or not np.all(np.isfinite(values)) for values in data.values()):
            raise ValueError(f"{name}: нужны три конечных значения каждого параметра.")
        return data

    inlet = components("inlet", ("r1", "c1a", "c1u", "reaction"))
    outlet = components("outlet", ("r2", "c2a", "c2u"))
    for data, radius, axial in ((inlet, "r1", "c1a"), (outlet, "r2", "c2a")):
        if data[radius][0] <= 0 or np.any(np.diff(data[radius]) <= 0) or np.any(data[axial] <= 0):
            raise ValueError("Радиусы должны возрастать, осевые скорости должны быть положительными.")
    if not np.isclose(inlet["r1"][0], outlet["r2"][0], rtol=0, atol=1e-6):
        raise ValueError("Для листа СТ требуется общий втулочный радиус на входе и выходе РК.")
    omega = point["rpm"] * np.pi/30
    inlet["u1"] = omega * inlet["r1"]
    outlet["u2"] = omega * outlet["r2"]
    inlet["alpha1"] = np.degrees(np.arctan2(inlet["c1a"], inlet["c1u"]))
    inlet["beta1"] = np.degrees(np.arctan2(inlet["c1a"], inlet["c1u"]-inlet["u1"]))
    outlet["beta2"] = np.degrees(np.arctan2(outlet["c2a"], outlet["u2"]-outlet["c2u"]))

    if len(parameters["sections"]) != 6:
        raise ValueError("Нужны три сечения СА, затем три сечения РК.")
    sections, throats = [], []
    for i, original in enumerate(parameters["sections"]):
        stator = i < 3
        k = i % 3
        row = dict(original["row"])
        name = "СА" if stator else "РК"
        section_name = f"{name}, {TITLES[k].lower()}"
        if row["row"] != name:
            raise ValueError("Порядок сечений: корень, середина, периферия СА, затем РК.")
        count = point["stator_count" if stator else "rotor_count"]
        radius = (inlet["r1"] if stator else outlet["r2"])[k] * 1000
        pitch = 2*np.pi*radius/count
        contour = np.concatenate([sample_curve(curve, np.linspace(0, 1, 2001))
                                  for curve in original["curves"]])
        if not np.allclose(contour[0], contour[-1], rtol=0, atol=1e-8):
            raise ValueError(f"{section_name}: начало и конец контура должны совпадать.")
        polygon = Polygon(contour)
        if not polygon.is_valid or polygon.area <= 0:
            raise ValueError(f"{section_name}: профиль должен образовывать простой замкнутый контур.")
        gap = polygon.distance(translate(polygon, yoff=pitch))
        if not 0 < gap <= pitch:
            raise ValueError(f"{section_name}: проход между соседними профилями отсутствует.")
        leading, trailing = section_edges(original)
        chord_vector = (np.asarray(trailing["center_mm"]) - np.asarray(leading["center_mm"]) +
                        [trailing["radius_mm"]+leading["radius_mm"], 0])
        width = np.ptp(contour[:, 0])
        chord = np.linalg.norm(chord_vector)
        if not 0 < width <= chord + 1e-6:
            raise ValueError(f"{section_name}: проверьте дуги кромок и осевую ширину.")
        circle = maximum_inscribed_circle(polygon, tolerance=1e-5)
        exit_angle = (inlet["alpha1"] if stator else outlet["beta2"])[k]
        required = pitch * np.sin(np.deg2rad(exit_angle))
        angle_by_gap = np.degrees(np.arcsin(gap/pitch))
        row.update(section=TITLES[k], count=count, radius_mm=radius, pitch_mm=pitch,
                   ba_mm=width, chord_mm=chord, gamma_deg=np.degrees(np.arcsin(min(1., width/chord))),
                   diameter_le_mm=2*leading["radius_mm"], diameter_te_mm=2*trailing["radius_mm"],
                   area_mm2=polygon.area, max_thickness_mm=2*circle.length,
                   thickness_center_mm=circle.coords[0], measured_gap_mm=gap,
                   target_gap_mm=required, effective_angle_deg=angle_by_gap, angle_out_deg=exit_angle)
        if not stator:
            row.update(angle_in_deg=inlet["beta1"][k], beta1=inlet["beta1"][k], beta2=exit_angle)
            row["step_opt"] = rotor_design_step(row)
        if "overlap_mm" in row:
            row["overlap_mm"] = np.ptp(contour[:, 1])-pitch
        sections.append(dict(original, row=row, sampled_contour=contour))
        throats.append(dict(row=name, section=TITLES[k], measured_mm=gap, required_mm=required,
                            delta_mm=gap-required, angle_error_deg=angle_by_gap-exit_angle))
    return point, sections, inlet, outlet, throats


def draw_sheet(doc, sections, inlet, outlet, *, point, rotor_note=None):
    ms = doc.modelspace()
    pair_width = max(np.ptp(s["sampled_contour"][:, 1])+s["row"]["pitch_mm"] for s in sections)
    profile_scale = min(PROFILE_SCALE, 200/pair_width, 95/max(s["row"]["ba_mm"] for s in sections))
    axial_extent = max(np.max(inlet["c1a"]), np.max(outlet["c2a"]))
    circumferential_extent = np.max(np.abs([inlet["c1u"], outlet["c2u"],
                                          inlet["c1u"]-inlet["u1"], outlet["c2u"]-outlet["u2"]]))
    speed_scale = min(SPEED_SCALE, 65/axial_extent, 100/max(circumferential_extent, 1))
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
        opts = dict(dimlfac=1/profile_scale, dimtxt=3.2, dimasz=2.25, dimexo=1.,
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
    rpm_text = f"{point['rpm']:,.0f}".replace(",", " ")
    summary = (f"πк = {point['pi_k']:g}  ·  n = {rpm_text} об/мин  ·  Dвт = {2000*inlet['r1'][0]:.2f} мм"
               f"  ·  G = {point['mass_flow_kg_s']:.4f} кг/с  ·  N = {point['shaft_power_kw']:.2f} кВт")
    label(summary.replace(".", ","), (425,554), 3.6, center=True)
    label(f"Сопловой аппарат  ·  Z = {point['stator_count']}", (425,532), 5.2, center=True)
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
            y += max(0., row["ba_mm"]*profile_scale-60)
        elif manual_stator:
            y += max(0., row["ba_mm"]*profile_scale-57)
        sign = 1 if stator else -1
        pitch = row["pitch_mm"]
        contour = section["sampled_contour"]
        x_extents = sign*np.r_[contour[:,1], contour[:,1]+pitch]*profile_scale
        origin = np.array([x-(x_extents.min()+x_extents.max())/2, y])
        left_edge = x_extents.min()+origin[0]

        def transform(points, step=0):
            axial, circ = np.asarray(points).T
            return profile_scale*np.stack([sign*(circ+step), -axial], axis=-1)+origin

        for j, step in enumerate((0., pitch)):
            layer = f"PROFILE_{i+1}_{j+1}"
            doc.layers.new(layer, dxfattribs={"color": 7, "lineweight": 35})
            expected.extend(add_contour(ms, section, lambda pts: transform(pts, step), sign, layer))
            if manual_stator:
                ms.add_lwpolyline(transform(section["camber_mm"], step),
                                  dxfattribs={"layer": "CAMBER"})

        le, te = section_edges(section)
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
        height_circles = max(transform(center)[1]+r*profile_scale for center,r in circles)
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
            ms.add_arc(circle_center, radius*profile_scale, phase-34, phase+34,
                       dxfattribs={"layer": "PASSAGE"})
        elif "circle_contacts_mm" not in section:
            for center, r in circles:
                ms.add_circle(transform(center), r*profile_scale, dxfattribs={"layer": "PASSAGE"})
        throat_a, throat_b = transform(contacts)
        line(throat_a, throat_b, "THROATS")
        for contact in (throat_a, throat_b):
            ms.add_circle(contact, .48, dxfattribs={"layer": "THROATS"})
        thickness_layer = "CONSTRUCTION" if stator else "THICKNESS"
        thickness_center = transform(row.get("display_circle_center_mm", row["thickness_center_mm"]))
        circle_diameter = row.get("display_circle_diameter_mm", row["max_thickness_mm"])
        ms.add_circle(thickness_center, circle_diameter*profile_scale/2,
                      dxfattribs={"layer": thickness_layer})
        for point in section.get("circle_contacts_mm", ()):
            ms.add_circle(transform(point), .48, dxfattribs={"layer": thickness_layer})
        if not stator:
            for axis in ([1.,0.], [0.,1.]):
                line(thickness_center-axis, thickness_center+axis, thickness_layer)
        if "display_circle_diameter_mm" in row:
            circle_edge = thickness_center + [circle_diameter*profile_scale/2, 0.]
            offset = ((25, 9), (24, 11), (14, 35))[k] if rotor_note else (13, 9)
            edge_callout(circle_edge, offset, circle_diameter)

        label(TITLES[k], (x,y+39), 4.1, center=True)
        about_y = 383 if stator else 207
        angle = "α" if stator else "β"
        if manual_stator:
            angles = (f"α1 расч. = {row['angle_out_deg']:.2f}°   ·   "
                      f"α по горлу = {row['effective_angle_deg']:.2f}°")
        else:
            angles = f"{angle}вых = {row['angle_out_deg']:.2f}°"
            if "angle_in_deg" in row:
                angles = f"{angle}вх = {row['angle_in_deg']:.2f}°   ·   " + angles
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
        u1 = np.array([inlet["u1"][k],0.])
        u2 = np.array([outlet["u2"][k],0.])
        w1, w2 = c1-u1, c2-u2
        for c, w in ((c1,w1), (c2,w2)):
            c_end = origin-speed_scale*c
            w_end = origin-speed_scale*w
            arrow(origin, c_end, "ABSOLUTE")
            arrow(origin, w_end, "RELATIVE")
            arrow(w_end, c_end, "BLADE_SPEED")
        label(f"α1 = {inlet['alpha1'][k]:.2f}°   ·   β1 = {inlet['beta1'][k]:.2f}°   ·   "
              f"β2 = {outlet['beta2'][k]:.2f}°   ·   α2 = {np.degrees(np.arctan2(c2[1],-c2[0])):.2f}°",
              (x,72), 3.15, center=True)
        speed_label = f"u = {u1[0]:.0f}" if np.isclose(u1[0], u2[0]) else f"u1/u2 = {u1[0]:.0f}/{u2[0]:.0f}"
        label(f"c1 = {np.linalg.norm(c1):.0f}   ·   w1 = {np.linalg.norm(w1):.0f}   ·   "
              f"{speed_label}   ·   c2 = {np.linalg.norm(c2):.0f}   ·   w2 = {np.linalg.norm(w2):.0f}",
              (x,62), 3.15, center=True)
        label(f"c1ₐ = {c1[1]:.0f}   ·   c1ᵤ = {c1[0]:.0f}   ·   c2ₐ = {c2[1]:.0f}   ·   c2ᵤ = {c2[0]:.0f}",
              (x,52), 3.15, center=True)

    speed_text = f"{1/speed_scale:.4g}".replace(".", ",")
    profile_text = f"{profile_scale:.4g}".replace(".", ",")
    label(f"Размеры в мм. Скорости в м/с. Векторы: {speed_text} м/с на 1 мм. Профили: {profile_text}:1.",
          (32,35), 3.2)
    if rotor_note:
        label(rotor_note, (32,25), 3.2)
    elif "parabola_construction" in sections[3]:
        label("РК: парабола по трём полюсам, корытце из двух дуг. Горло a = t·sin(β2)/m.",
              (32,25), 3.2)
    else:
        label("Горла измерены по обводам. Треугольники взяты из расчёта.", (32,25), 3.2)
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


def build_sheet_1(parameters, dxf_path, *, pdf_path=None):
    """Write a verified A1 sheet and report measured and required throat widths."""
    point, sections, inlet, outlet, throats = prepare_sheet(parameters)
    dxf = Path(dxf_path).resolve()
    pdf = Path(pdf_path).resolve() if pdf_path is not None else dxf.with_suffix(".pdf")
    if dxf.suffix.lower() != ".dxf" or pdf.suffix.lower() != ".pdf":
        raise ValueError("Укажите пути с расширениями .dxf и .pdf.")
    doc = ezdxf.new("R2010", units=4)
    doc.header["$MEASUREMENT"] = 1
    expected = draw_sheet(doc, sections, inlet, outlet, point=point, rotor_note=parameters.get("note"))
    zoom.window(doc.modelspace(), (0,0), PAGE)
    dxf.parent.mkdir(parents=True, exist_ok=True)
    pdf.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dxf.parent) as temp_dxf, TemporaryDirectory(dir=pdf.parent) as temp_pdf:
        staged_dxf = Path(temp_dxf)/dxf.name
        staged_pdf = Path(temp_pdf)/pdf.name
        doc.saveas(staged_dxf)
        loaded, error = read_verified_dxf(staged_dxf, expected)
        if (len(loaded.modelspace().query("DIMENSION")) != 18 or
                len({loaded.entitydb[h].dxf.layer for h, _, _ in expected}) != 12):
            raise ValueError("В DXF листа должны быть 12 контуров и 18 размеров.")
        with plt.rc_context({"pdf.fonttype": 42}):
            fig = plt.figure(figsize=tuple(value/25.4 for value in PAGE), facecolor="white")
            try:
                ax = fig.add_axes([0,0,1,1])
                backend = MatplotlibBackend(ax, adjust_figure=False)
                config = Configuration(background_policy=BackgroundPolicy.WHITE)
                Frontend(RenderContext(loaded), backend, config=config).draw_layout(
                    loaded.modelspace(), finalize=True)
                ax.set(xlim=(0,PAGE[0]), ylim=(0,PAGE[1]), aspect="equal")
                ax.axis("off")
                fig.savefig(staged_pdf)
            finally:
                plt.close(fig)
        staged_dxf.replace(dxf)
        staged_pdf.replace(pdf)
    return dict(dxf=dxf, pdf=pdf, dxf_error_mm=error, throats=throats)


def print_sheet_result(result):
    for row in result["throats"]:
        print(f"{row['row']} · {row['section']}: "
              f"горло {row['measured_mm']:.3f} мм, по треугольнику {row['required_mm']:.3f} мм, "
              f"разница {row['delta_mm']:+.3f} мм")
    print(f"{result['dxf']} | 12 контуров, 18 размеров, отклонение DXF {result['dxf_error_mm']:.2g} мм")
    print(result["pdf"])


def main():
    parser = ArgumentParser(description="Собрать лист 1 из JSON с рассчитанным вариантом.")
    parser.add_argument("parameters", type=Path)
    parser.add_argument("dxf", type=Path, help="Путь к листу DXF. PDF будет записан рядом.")
    args = parser.parse_args()
    try:
        parameters = json.loads(args.parameters.read_text(encoding="utf-8-sig"))
        result = build_sheet_1(parameters, args.dxf)
    except (TypeError, KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print_sheet_result(result)


if __name__ == "__main__":
    main()




def build_sheet_1_cdw(parameters, path):
    """Build a KOMPAS A1 drawing directly from calculated parameters."""
    from sheet_cdw import export_sheet
    return export_sheet(parameters, path)
