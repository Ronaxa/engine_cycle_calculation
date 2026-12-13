"""Sheet 1 with the manual-reference stator and latest rotor sections."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd
from shapely import maximum_inscribed_circle
from shapely.affinity import translate
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points

from build_sheet_46900 import export_sheet, sample_curve, sheet_parameters
from build_sheet_1_latest import build_sheet_sections
from build_stator_manual_reference import WIDTHS, SHAPES, profile_curves, mean_line
from build_two_parabola_trial import serialize
from profiles import trace

STEM = "ST_53272_Z48_sheet_1_manual_SA"
NOTE = "СА по ручному эскизу. Горла измерены по обводам. Треугольники — расчётный режим."


def stator_section(reference, width, parameters):
    row = dict(reference)
    pitch = row["pitch_mm"]
    curves = profile_curves(width, parameters, row["diameter_le_mm"]/2, row["diameter_te_mm"]/2)
    profile = Polygon(trace(curves, 3000))
    neighbor = translate(profile, yoff=pitch)
    assert profile.is_valid and not profile.intersects(neighbor)
    np.testing.assert_allclose(profile.bounds[2]-profile.bounds[0], width, atol=1e-8)
    gap = profile.distance(neighbor)
    circle = maximum_inscribed_circle(profile, tolerance=1e-5)
    chord = np.hypot(width, parameters[0])
    row.update(
        ba_mm=width, chord_mm=chord, gamma_deg=np.degrees(np.arcsin(width/chord)),
        effective_angle_deg=np.degrees(np.arcsin(gap/pitch)), measured_gap_mm=gap,
        max_thickness_mm=2*circle.length, thickness_center_mm=list(circle.coords[0]),
        area_mm2=profile.area,
    )
    return dict(row=row, curves=serialize(curves), edge_indices=(-1, 1),
                camber_mm=mean_line(curves, profile))


def build_current_sections():
    sections, inlet, outlet = build_sheet_sections()
    sections[:3] = [stator_section(s["row"], w, p) for s, w, p in zip(sections[:3], WIDTHS, SHAPES)]
    np.testing.assert_allclose([s["row"]["measured_gap_mm"] for s in sections[:3]],
                               [4.4512, 5.4264, 7.4461], atol=1e-4, rtol=0)
    for section, wall_indices in ((sections[3], (0, 4)), (sections[4], (0, 3))):
        row = section["row"]
        center = Point(row["display_circle_center_mm"])
        contacts = []
        for i in wall_indices:
            wall = LineString(sample_curve(section["curves"][i], np.linspace(0, 1, 6001)))
            contact = nearest_points(center, wall)[1]
            np.testing.assert_allclose(center.distance(contact), row["display_circle_diameter_mm"]/2,
                                       atol=1e-5, rtol=0)
            contacts.append(contact.coords[0])
        section["circle_contacts_mm"] = contacts
    return sections, inlet, outlet


def current_variant_tables():
    """Report the radial solution and the final sheet geometry."""
    sections, inlet, outlet = build_current_sections()
    rows = pd.DataFrame(section["row"] for section in sections)
    blade_counts = rows.groupby("row", sort=False)["count"].first()
    operating_point = pd.DataFrame([{
        "Частота СТ, об/мин": round(inlet["frequency_rpm"]),
        "Z СА": blade_counts["СА"],
        "Z РК": blade_counts["РК"],
        "D втулки, мм": 2000 * inlet["r1"][0],
        "G газа, кг/с": inlet["mass_flow_kg_s"],
        "Мощность СТ, кВт": inlet["shaft_power_w"] / 1000,
        "Среднее p₂, кПа": inlet["exit_pressure_pa"] / 1000,
    }])
    triangles = pd.DataFrame({
        "r₁, мм": 1000 * inlet["r1"], "r₂, мм": 1000 * outlet["r2"],
        "α₁, °": inlet["alpha1"], "β₁, °": inlet["beta1"],
        "α₂, °": np.degrees(np.arctan2(outlet["c2a"], -outlet["c2u"])),
        "β₂, °": outlet["beta2"],
        "c₁ₐ, м/с": inlet["c1a"], "c₁ᵤ, м/с": inlet["c1u"], "u₁, м/с": inlet["u1"],
        "c₂ₐ, м/с": outlet["c2a"], "c₂ᵤ, м/с": outlet["c2u"], "u₂, м/с": outlet["u2"],
        "ρ на входной струйке": inlet["reaction"], "M(c₁)": inlet["M_c1"], "M(w₂)": outlet["M_w2"],
    }, index=pd.Index(rows.loc[rows["row"] == "РК", "section"], name="Сечение"))
    rows["t/b"] = rows["pitch_mm"] / rows["chord_mm"]
    geometry = rows.set_index(["row", "section"]).rename_axis(["Венец", "Сечение"])
    columns = {
        "ba_mm": "bₐ, мм", "chord_mm": "b, мм", "pitch_mm": "t, мм", "t/b": "t/b",
        "diameter_le_mm": "Ø входа, мм", "diameter_te_mm": "Ø выхода, мм",
        "area_mm2": "Площадь, мм²", "max_thickness_mm": "cₘₐₓ, мм",
        "measured_gap_mm": "Горло по обводам, мм", "effective_angle_deg": "Угол по горлу, °",
    }
    return operating_point, triangles, geometry[list(columns)].rename(columns=columns)


def main():
    parser = ArgumentParser(description="Собрать утверждённый лист 1 или выгрузить его параметры.")
    parser.add_argument("--write-parameters", type=Path, help="Сохранить параметры в JSON для sheet_1.py.")
    args = parser.parse_args()
    sections, inlet, outlet = build_current_sections()
    if args.write_parameters is not None:
        parameters = sheet_parameters(sections, inlet, outlet, note=NOTE)
        path = args.write_parameters
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(parameters, ensure_ascii=False, indent=2, allow_nan=False,
                                   default=lambda number: number.tolist()) + "\n", encoding="utf-8")
        print(path.resolve())
    else:
        export_sheet(sections, inlet, outlet, STEM, rotor_note=NOTE)


if __name__ == "__main__":
    main()


def export_current_cdw():
    from sheet_1 import build_sheet_1_cdw
    data = sheet_parameters(*build_current_sections(), note=NOTE)
    return build_sheet_1_cdw(data, Path(__file__).resolve().parents[2]/"output"/"CDW"/"Лопатки_A1_35_55.cdw")




