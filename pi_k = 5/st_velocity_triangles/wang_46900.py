"""Wang profile geometry for the 46,900 rpm power turbine, using article §3.1.1."""
from pathlib import Path
import sys

import numpy as np
from shapely import maximum_inscribed_circle
from shapely.affinity import translate
from scipy.optimize import minimize_scalar
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wang_profiles"))
from profiles import Curve, controls, cross, quartic_tail, reference_geometry, trace

# Trailing-edge circumferential position, throat tangent angle, and four
# Bézier handle fractions, selected for clearance, overlap and section area.
ROTOR_SHAPES = (
    (-5.19868, -40.72328, (.620151, .686206, .211305, .397725)),
    (-7.7235024475, -49.70133, (.765338, .874174, .226831, .182839)),
    (-9.4440317086, -51.57133, (.918764, .601433, .189938, .275954)),
)


# Fixed axial widths and enlarged leading edges for the fuller inlet sections.
# Chords still decrease with radius; the angles and throat targets come from the stage.
REFINED_PROFILES = (
    dict(axial_width=11.10, leading_radius=.52, inlet_wedge=29.032550,
         shape=(-5.110616, -47.224137, (.744492, .549163, .217682, .611988))),
    dict(axial_width=9.70, leading_radius=.46, inlet_wedge=40.354090,
         shape=(-6.288370, -52.401515, (.603732, .474374, .545564, .282381))),
    dict(axial_width=8.25, leading_radius=.39, inlet_wedge=34.027035,
         shape=(-7.925345, -56.214974, (.515105, .730040, .552248, .250630))),
)


def adjust_surface(curve, offsets, *, keep_end_curvature=False):
    """Refine the section while retaining its edge tangent and throat curvature."""
    points = curve.points.copy()
    while len(points) < 9:
        weights = (np.arange(1, len(points))/len(points))[:, None]
        inner = weights*points[:-1] + (1-weights)*points[1:]
        points = np.vstack((points[0], inner, points[-1]))
    end = -3 if keep_end_curvature else -2
    points[2:end, 1] += offsets
    return Curve(points)


def rotor_profile(section, shape, outlet_wedge, *, axial_width=None, leading_radius=None,
                  inlet_wedge=None, require_overlap=True, surface_offsets=None,
                  circle_station=None):
    old = section["row"]
    te_y, angle, handles = shape
    ba, pitch, gap_target = (old[key] for key in ("ba_mm", "pitch_mm", "target_gap_mm"))
    ba = ba if axial_width is None else axial_width
    leading_radius = old["diameter_le_mm"]/2 if leading_radius is None else leading_radius
    beta1, beta2 = old["beta1"], old["beta2"]
    if inlet_wedge is None:
        inlet_wedge = np.interp(beta1, [30,60,90,120,150], [45,35,25,17,10])
    params = dict(le=[0., 0.], te=[ba, te_y], throat_tangent_deg=angle,
                  pitch_mm=pitch, throat_mm=gap_target,
                  in_metal=beta1, out_metal=beta2, in_flow=beta1, out_flow=beta2,
                  r_le_mm=leading_radius, r_te_mm=old["diameter_te_mm"]/2,
                  wedge_in=inlet_wedge,
                  wedge_out=outlet_wedge)
    a,d,b,e,throat,ts,tp,us,up,th,rear,front = reference_geometry(params)
    cp = controls(a, throat, ts, th, handles[:2])
    d1, d2 = 3*(cp[3]-cp[2]), 6*(cp[3]-2*cp[2]+cp[1])
    curvature = cross(d1, d2)/np.linalg.norm(d1)**3
    tail = quartic_tail(throat, b, th, us, curvature)
    pressure = Curve(controls(d,e,tp,up,handles[2:])).reverse()
    suction = Curve(cp)
    if surface_offsets is not None:
        suction = adjust_surface(suction, surface_offsets[:4], keep_end_curvature=True)
        pressure = adjust_surface(pressure, surface_offsets[4:])
    curves = [suction, tail, *rear, pressure, *front]

    q = tail.points
    tail_d1, tail_d2 = 4*(q[1]-q[0]), 12*(q[2]-2*q[1]+q[0])
    np.testing.assert_allclose(d1/np.linalg.norm(d1), tail_d1/np.linalg.norm(tail_d1), atol=1e-10)
    np.testing.assert_allclose(curvature, cross(tail_d1, tail_d2)/np.linalg.norm(tail_d1)**3, atol=1e-9)
    for curve, direction in ((curves[0],1), (tail,1), (pressure,-1)):
        assert np.min(direction*np.diff(curve.trace(np.linspace(0,1,1001))[:,0])) >= -1e-8

    ring = trace(curves, 2000)
    poly = Polygon(ring)
    neighbor = translate(poly, yoff=pitch)
    overlap = np.ptp(ring[:,1])-pitch
    assert poly.is_valid and not poly.intersects(neighbor)
    if require_overlap:
        assert overlap > .20
    a_contact, b_contact = nearest_points(poly, neighbor)
    assert max(a_contact.x,b_contact.x) >= .9*ba
    gap = poly.distance(neighbor)
    np.testing.assert_allclose(gap, gap_target, atol=1e-4)
    np.testing.assert_allclose(np.degrees(np.arcsin(gap/pitch)), beta2, atol=.002)
    mic = maximum_inscribed_circle(poly, tolerance=1e-5)
    chord = np.hypot(ba, te_y)
    row = dict(old, ba_mm=ba, diameter_le_mm=2*leading_radius, chord_mm=chord, gamma_deg=np.degrees(np.arcsin(ba/chord)), area_mm2=poly.area,
               measured_gap_mm=gap, effective_angle_deg=np.degrees(np.arcsin(gap/pitch)),
               max_thickness_mm=2*mic.length,
               thickness_center_mm=list(mic.coords[0]))
    if circle_station is not None:
        y_min, y_max = poly.bounds[1], poly.bounds[3]
        cut = poly.intersection(LineString([(circle_station, y_min), (circle_station, y_max)]))
        low, high = cut.bounds[1], cut.bounds[3]
        result = minimize_scalar(
            lambda y: -Point(circle_station, y).distance(poly.boundary),
            bounds=(low, high), method="bounded",
        )
        circle_center = Point(circle_station, result.x)
        assert result.success and poly.contains(circle_center)
        row["display_circle_center_mm"] = [circle_station, result.x]
        row["display_circle_diameter_mm"] = -2*result.fun
    if require_overlap:
        row["overlap_mm"] = overlap
    serialized = []
    for curve in curves:
        if isinstance(curve, Curve):
            serialized.append(dict(type="bezier", points_mm=curve.points.tolist()))
        else:
            serialized.append(dict(type="arc", center_mm=curve.center.tolist(), radius_mm=curve.radius,
                                   start_rad=curve.start, end_rad=curve.end))
    return dict(row=row, curves=serialized)
