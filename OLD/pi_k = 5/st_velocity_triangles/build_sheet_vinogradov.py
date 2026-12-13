"""Three rotor sections using the parabola construction in Vinogradov, pp. 17–20."""

import numpy as np
from shapely import maximum_inscribed_circle
from shapely.affinity import translate
from shapely.geometry import Polygon
from shapely.ops import nearest_points

from build_sheet_46900 import export_sheet, rotor_design_step
from build_sheet_axial import sections_for_axial_case
from profiles import Arc, Curve, normal, tangent, trace

# Circumferential offset, leading-edge radius, trailing wedge, inlet angle
# correction, inlet wedge, and ratio of the two pressure-side arc radii.
ROTOR = (
    (-5.3849063510, .8988342349, 4.0006908450, 4.9860878552, 6.0182976921, 7.6270749115),
    (-7.3681529984, .2691096989, 5.3994358525, 3.8686189606, 53.4020515775, 13.3397835651),
    (-8.8688379427, .2448392360, 6.1387756343, -8.8805737927, 23.6234002723, 114.6406927827),
)
STEM = "ST_53272_sheet_1_A1_Z48_Vinogradov"


def angle(vector):
    return np.arctan2(vector[1], vector[0])


def clockwise_arc(center, radius, start, end):
    first, last = angle(start-center), angle(end-center)
    return Arc(center, radius, first, first-(first-last) % (2*np.pi))


def profile_curves(row, parameters):
    offset, r1, wedge_out, incidence, wedge_in, radius_ratio = parameters
    ba, beta1, beta2 = (row[key] for key in ("ba_mm", "beta1", "beta2"))
    r2 = row["diameter_te_mm"]/2
    c1, c2 = np.array([r1, 0.]), np.array([ba-r2, offset])
    inlet_heading = 90-beta1-incidence
    outlet_heading = beta2-90
    tl, tg, tf, th = map(tangent, (inlet_heading+wedge_in/2, inlet_heading-wedge_in/2,
                                  outlet_heading-wedge_out/2, outlet_heading+wedge_out/2))
    nl, ng, nf, nh = map(normal, (tl, tg, tf, th))
    l, g = c1+r1*nl, c1-r1*ng
    f, h = c2+r2*nf, c2-r2*nh
    lengths = np.linalg.solve(np.column_stack((tl, tf)), f-l)
    assert np.min(lengths) > 0
    pole = l + lengths[0]*tl

    # Internal tangency of the two pressure-side circles in Fig. 2.3.
    # Their center separation equals the difference between the radii.
    chord = h-g
    difference = ng-radius_ratio*nh
    a = difference @ difference - (1-radius_ratio)**2
    b = chord @ difference
    radius_in = (-b + np.sqrt(b*b-a*(chord @ chord)))/a
    radius_out = radius_ratio*radius_in
    center_in, center_out = g-radius_in*ng, h-radius_out*nh
    joint_normal = (center_out-center_in)/(radius_in-radius_out)
    joint_angle = angle(joint_normal)
    assert angle(nh) < joint_angle < angle(ng)
    np.testing.assert_allclose(np.linalg.norm(joint_normal), 1., atol=1e-8)
    return [
        Curve(np.array([l, pole, f])),
        clockwise_arc(c2, r2, f, h),
        Arc(center_out, radius_out, angle(nh), joint_angle),
        Arc(center_in, radius_in, joint_angle, angle(ng)),
        clockwise_arc(c1, r1, g, l),
    ]


def build_section(base, parameters):
    offset, r1, wedge_out, incidence, _, _ = parameters
    curves = profile_curves(base, parameters)
    row = dict(base)
    row.pop("display_circle_center_mm", None)
    row.pop("display_circle_diameter_mm", None)
    polygon = Polygon(trace(curves, 2400))
    neighbor = translate(polygon, yoff=row["pitch_mm"])
    assert polygon.is_valid and not polygon.intersects(neighbor)
    gap = polygon.distance(neighbor)
    beta2 = row["beta2"]
    a_ideal = row["pitch_mm"]*np.sin(np.deg2rad(beta2))
    throat_factor = a_ideal/gap
    assert 1.05 - 1e-5 <= throat_factor <= 1.10 + 1e-5
    first, second = nearest_points(polygon, neighbor)
    r2 = curves[1].radius
    throat_center = curves[1].center + [0., row["pitch_mm"]]
    throat_contact = np.array(first.coords[0])
    radial = throat_center - throat_contact
    np.testing.assert_allclose(np.linalg.norm(radial), gap+r2, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(np.array(second.coords[0])-throat_center),
                               r2, atol=1e-5)
    tangent_at_throat = normal(-radial)
    relief = np.degrees(angle(tangent_at_throat))-(beta2-90-wedge_out/2)
    assert 5 <= relief <= 15
    inscribed = maximum_inscribed_circle(polygon, tolerance=1e-5)
    chord = np.hypot(row["ba_mm"], offset)
    lo_x, lo_y, hi_x, hi_y = polygon.bounds
    np.testing.assert_allclose(hi_x-lo_x, row["ba_mm"], atol=1e-5)
    overlap = hi_y-lo_y-row["pitch_mm"]
    assert overlap > 0
    row.update(
        method="Метод парабол по Виноградову", chord_mm=chord,
        gamma_deg=np.degrees(np.arcsin(row["ba_mm"]/chord)), diameter_le_mm=2*r1,
        target_gap_mm=a_ideal/throat_factor, measured_gap_mm=gap, throat_factor=throat_factor,
        max_thickness_mm=2*inscribed.length, thickness_center_mm=list(inscribed.coords[0]),
        area_mm2=polygon.area, overlap_mm=overlap,
        effective_angle_deg=np.degrees(np.arcsin(gap/row["pitch_mm"])),
        incidence_deg=incidence, outlet_wedge_deg=wedge_out, relief_deg=relief,
    )
    row["step_opt"] = rotor_design_step(row)
    result = [dict(type="bezier", points_mm=curves[0].points.tolist())]
    for arc in curves[1:]:
        result.append(dict(type="arc", center_mm=arc.center.tolist(), radius_mm=arc.radius,
                           start_rad=arc.start, end_rad=arc.end))
    return dict(row=row, curves=result, edge_indices=(4, 1),
                parabola_construction=(curves[0].points, throat_center, gap+r2, throat_contact))


def main():
    sections, inlet, outlet = sections_for_axial_case()
    sections[3:] = [build_section(s["row"], params) for s, params in zip(sections[3:], ROTOR)]
    for key in ("chord_mm", "area_mm2", "max_thickness_mm"):
        assert np.all(np.diff([section["row"][key] for section in sections[3:]]) < 0), key
    for s in sections[3:]:
        r = s["row"]
        print(" | ".join(f"{key}={r[key]}" for key in (
            "section", "ba_mm", "chord_mm", "area_mm2", "max_thickness_mm",
            "measured_gap_mm", "throat_factor", "overlap_mm", "relief_deg",
        )))
    export_sheet(sections, inlet, outlet, STEM, rpm=53272)


if __name__ == "__main__":
    main()
