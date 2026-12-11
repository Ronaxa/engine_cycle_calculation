"""Sheet 1 with the manual-reference stator and latest rotor sections."""

import numpy as np
from shapely import maximum_inscribed_circle
from shapely.affinity import translate
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points

from build_sheet_46900 import export_sheet
from build_sheet_1_latest import build_sheet_sections
from build_stator_manual_reference import WIDTHS, SHAPES, profile_curves, mean_line
from build_two_parabola_trial import serialize
from profiles import trace
from build_sheet_46900 import sample_curve

STEM = "ST_53272_Z48_sheet_1_manual_SA"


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


def main():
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
    export_sheet(sections, inlet, outlet, STEM, rpm=53272,
                 rotor_note="СА по ручному эскизу. Горла измерены по обводам. Треугольники — расчётный режим.")


if __name__ == "__main__":
    main()
