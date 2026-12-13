"""Sheet 1 for the axial-exit power turbine and the latest rotor sections."""

import numpy as np
from shapely import maximum_inscribed_circle
from shapely.affinity import translate
from shapely.geometry import Point, Polygon

from build_sheet_46900 import export_sheet, rotor_design_step
from build_sheet_axial import sections_for_axial_case
from build_root_larger_fixed_circle import build_thick_root, DIAMETER as ROOT_DIAMETER
from build_mid_circle_quarter import build_quarter_section, CENTER_OFFSET as MID_OFFSET
from build_mid_circle_quarter import DIAMETER as MID_DIAMETER, X_FRACTION, SUCTION, PRESSURE
from build_tip_curved import build_curved_tip, TIP_FRACTION, CIRCLE_OFFSET as TIP_OFFSET, DIAMETER as TIP_DIAMETER
from build_two_parabola_trial import serialize
from profiles import trace
from profiles import Curve, Arc
from scipy.optimize import minimize_scalar

STEM = "ST_53272_Z48_sheet_1_latest"


def rotor_section(reference, curves, circle_center, circle_diameter, edge_indices):
    row = dict(reference)
    pitch = row["pitch_mm"]
    outline = trace(curves, 3000)
    polygon = Polygon(outline)
    adjacent = translate(polygon, yoff=pitch)
    assert polygon.is_valid and not polygon.intersects(adjacent)
    gap = polygon.distance(adjacent)
    overlap = np.ptp(outline[:, 1])-pitch
    assert overlap > 0
    np.testing.assert_allclose(np.ptp(outline[:, 0]), row["ba_mm"], atol=1e-7)
    center = Point(circle_center)
    assert polygon.covers(center)
    np.testing.assert_allclose(center.distance(polygon.boundary), circle_diameter/2,
                               atol=1e-5, rtol=0)
    maximum = maximum_inscribed_circle(polygon, tolerance=1e-5)
    le, te = (curves[i] for i in edge_indices)
    ends = np.array([le.center-[le.radius, 0.], te.center+[te.radius, 0.]])
    chord = np.linalg.norm(np.diff(ends, axis=0))
    row.update(
        method="актуальные сечения", chord_mm=chord,
        gamma_deg=np.degrees(np.arcsin(row["ba_mm"]/chord)),
        diameter_le_mm=2*le.radius, diameter_te_mm=2*te.radius,
        max_thickness_mm=2*maximum.length, thickness_center_mm=list(maximum.coords[0]),
        display_circle_center_mm=circle_center, display_circle_diameter_mm=circle_diameter,
        area_mm2=polygon.area, overlap_mm=overlap, measured_gap_mm=gap,
        effective_angle_deg=np.degrees(np.arcsin(gap/pitch)),
    )
    row["step_opt"] = rotor_design_step(row)
    return dict(row=row, curves=serialize(curves), edge_indices=edge_indices)


def root_with_new_nose(curves, center):
    """Keep the axial datum, edge tangents and both construction-circle contacts."""
    nose = curves[-1]
    radius = 0.5
    for i in (-2, -1):
        arc = curves[i]
        curves[i] = Arc(np.array([radius, 0.]), radius, arc.start, arc.end)
    for i in (0, 4):
        wall = curves[i] if i == 0 else curves[i].reverse()
        p = wall.points.copy()
        shift = (radius - nose.radius) * p[0] / nose.radius
        if i == 0:
            p[:2] += shift
        else:
            # Bernstein correction (1-t)^6 (1-t/q)^2 (1+(6+2/q)t).
            # Double zero at tangency q, zero slope at t=0.
            q = minimize_scalar(lambda t: np.linalg.norm(wall.trace(np.array([t]))[0]-center),
                                bounds=(0, 1), method="bounded", options={"xatol":1e-13}).x
            a, b = 1-1/q, 7+2/q
            weights = np.array([1., 1., (a*a+2*a*b)/36, a*a*b/84])
            p[:4] += weights[:, None]*shift
        curves[i] = Curve(p) if i == 0 else Curve(p).reverse()
    return curves


def build_sheet_sections():
    sections, inlet, outlet = sections_for_axial_case()
    root, middle, tip = (s["row"] for s in sections[3:])
    root_curves, _, root_center = build_thick_root(root)
    root_with_new_nose(root_curves, root_center)
    mid_curves, _ = build_quarter_section(middle, 1, SUCTION, PRESSURE)
    tip_curves = build_curved_tip(tip)
    sections[3:] = [
        rotor_section(root, root_curves, root_center, ROOT_DIAMETER, (-1, 2)),
        rotor_section(middle, mid_curves, [X_FRACTION*middle["ba_mm"], MID_OFFSET], MID_DIAMETER, (-1, 1)),
        rotor_section(tip, tip_curves, [TIP_FRACTION*tip["ba_mm"], TIP_OFFSET], TIP_DIAMETER, (-1, 1)),
    ]
    rotor_rows = [section["row"] for section in sections[3:]]
    np.testing.assert_allclose([r["measured_gap_mm"] for r in rotor_rows],
                               [3.801890, 4.581768, 3.260987], atol=1e-5, rtol=0)
    for key in ("chord_mm", "area_mm2", "max_thickness_mm"):
        assert np.all(np.diff([r[key] for r in rotor_rows]) < 0), key
    return sections, inlet, outlet


def main():
    sections, inlet, outlet = build_sheet_sections()
    rotor_rows = [section["row"] for section in sections[3:]]
    for row in rotor_rows:
        print(f"{row['section']}: d1={row['diameter_le_mm']:.4f}; "
              f"F={row['area_mm2']:.3f}; a={row['measured_gap_mm']:.6f}; "
              f"окружность={row['display_circle_diameter_mm']:.2f}")
    export_sheet(sections, inlet, outlet, STEM, rpm=53272,
                 rotor_note="РК: горла измерены по обводам. Треугольники взяты из расчётного режима.")


if __name__ == "__main__":
    main()
