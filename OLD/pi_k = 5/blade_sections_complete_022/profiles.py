"""Construct the six planar cascade profiles of stage 2 in notebook coordinates (mm)."""
import json
from pathlib import Path
from dataclasses import dataclass
from math import comb

import numpy as np
from scipy.optimize import brentq, minimize
from shapely import maximum_inscribed_circle
from shapely.affinity import translate
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parent
EXPORT = ROOT.parent / 'export/axial_short'
SOURCE = json.loads((ROOT / 'sections.json').read_text(encoding='utf-8'))
METHODS = ('Волков', 'Wang')
ROWS = ('СА2', 'РК2')
SECTION_NAMES = ('Втулка', 'Среднее', 'Периферия')


def unit(v):
    return v / np.linalg.norm(v)


def tangent(degrees):
    rad = np.deg2rad(degrees)
    return np.array([np.cos(rad), np.sin(rad)])


def normal(v):
    return np.array([-v[1], v[0]])


def cross(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


@dataclass
class Curve:
    points: np.ndarray

    def trace(self, t):
        n = len(self.points)-1
        basis = np.stack([comb(n,i)*t**i*(1-t)**(n-i) for i in range(n+1)], axis=1)
        return basis @ self.points

    def reverse(self):
        return Curve(self.points[::-1])


@dataclass
class Arc:
    center: np.ndarray
    radius: float
    start: float
    end: float

    def trace(self, t):
        angle = self.start + t*(self.end-self.start)
        return self.center + self.radius*np.stack([np.cos(angle),np.sin(angle)], axis=1)


def trace(curves, samples=160):
    spans = [c.trace(np.linspace(0,1,samples+1)) for c in curves]
    for v,w in zip(spans, spans[1:]+spans[:1]):
        np.testing.assert_allclose(v[-1],w[0],atol=1e-10)
    return np.concatenate([a[:-1] for a in spans])


def controls(a, b, ta, tb, fractions):
    # Intersection of the endpoint tangents. Volkov's upper base is 1/3 of the lower one.
    distances = np.linalg.solve(np.column_stack([ta, tb]), b-a)
    if np.min(distances) <= 0:
        raise ValueError(f'Tangent intersection outside segment: {distances}')
    return np.array([a, a + fractions[0]*distances[0]*ta,
                     b - fractions[1]*distances[1]*tb, b])


def fair_cubic(a, b, ta, tb):
    # Select the two free Bezier handles by minimizing integrated squared curvature.
    t = np.linspace(0, 1, 81)[:, None]
    def objective(fractions):
        cp = controls(a, b, ta, tb, fractions)
        diff = np.diff(cp, axis=0)
        first = 3*((1-t)**2*diff[0] + 2*t*(1-t)*diff[1] + t**2*diff[2])
        second = 6*((1-t)*(diff[1]-diff[0]) + t*(diff[2]-diff[1]))
        density = cross(first, second)**2 / np.linalg.norm(first, axis=1)**5
        return np.linalg.norm(b-a)*np.trapezoid(density, t[:, 0])
    sol = minimize(objective, [2/3, 2/3], bounds=[(.35, .9)]*2, method='L-BFGS-B')
    if not sol.success:
        raise RuntimeError(sol.message)
    return controls(a, b, ta, tb, sol.x)


def quartic_tail(a, b, ta, tb, curvature):
    # Local chordwise coordinate. The five conditions fix a quartic ordinate:
    # two positions, two slopes and the signed curvature at the throat.
    axis = unit(b-a)
    up = normal(axis)
    length = np.linalg.norm(b-a)
    slopes = np.array([v@up/(v@axis) for v in (ta, tb)])
    c1 = slopes[0]
    c2 = .5*curvature*length*(1+c1**2)**1.5
    c4 = slopes[1]+2*c1+c2
    c3 = -c1-c2-c4
    coeff = (0.,c1,c2,c3,c4)
    y = [sum(coeff[k]*comb(i,k)/comb(4,k) for k in range(i+1)) for i in range(5)]
    return Curve(a + length*(np.outer(np.linspace(0,1,5),axis) + np.outer(y,up)))


def reference_geometry(p):
    """Common edge contacts, tangents, throat and circular arcs in the planar cascade."""
    inlet, outlet = 90-p['in_metal'], p['out_metal']-90
    ts, tp = tangent(inlet+p['wedge_in']), tangent(inlet)
    us, up = tangent(outlet-p['wedge_out']), tangent(outlet)
    tin, tout = tangent(90-p['in_flow']), tangent(p['out_flow']-90)
    le, te = np.array(p['le']), np.array(p['te'])
    r1, r2 = p['r_le_mm'], p['r_te_mm']
    # Our saved ba and b use axial edge extrema, not stagnation points.
    c1, c2 = le+np.array([r1, 0.]), te-np.array([r2, 0.])
    a, d = c1+r1*normal(ts), c1-r1*normal(tp)
    b, e = c2+r2*normal(us), c2-r2*normal(up)
    throat_tan = tangent(p['throat_tangent_deg'])
    throat = c2+[0, p['pitch_mm']]-(p['throat_mm']+r2)*normal(throat_tan)
    def phase(v):
        return np.arctan2(v[1], v[0])
    # Split edges at the flow division and discharge points, so the chord snaps to both.
    rear_arc = [Arc(c2, r2, phase(normal(us)), 0.),
                Arc(c2, r2, 0., phase(-normal(up)))]
    front_arc = [Arc(c1, r1, phase(-normal(tp)), -np.pi),
                 Arc(c1, r1, -np.pi, phase(ts)-1.5*np.pi)]

    return a, d, b, e, throat, ts, tp, us, up, throat_tan, rear_arc, front_arc


def section(method, p):
    a,d,b,e,throat,ts,tp,us,up,throat_tan,rear_arc,front_arc = reference_geometry(p)
    if method == 'Wang':
        fair_front = fair_cubic(a, throat, ts, throat_tan)
        fair_pressure = fair_cubic(d, e, tp, up)
        full_front = controls(a, throat, ts, throat_tan, (.94, .94))
        full_pressure = controls(d, e, tp, up, (.27, .27))

        def wang_sides(blend):
            cp = fair_front + blend*(full_front-fair_front)
            first = 3*(cp[3]-cp[2])
            second = 6*(cp[3]-2*cp[2]+cp[1])
            curvature = cross(first, second)/np.linalg.norm(first)**3
            suction = [Curve(cp), quartic_tail(throat, b, throat_tan, us, curvature)]
            pressure = [Curve(fair_pressure + blend*(full_pressure-fair_pressure))]
            return suction, pressure
    elif method == 'Волков':
        # The baseline circle supplies its centre and the direction defining epsilon.
        direction = unit(np.diff(p['design_contacts'], axis=0)[0])
        thick_tan = -normal(direction)
        center = np.array(p['thickness_center'])
        half = p['max_thickness_mm']/2
        upper, lower = center+half*direction, center-half*direction
        def piece(start, end, t0, t1):
            cp = controls(start, end, t0, t1, (2/3, 2/3))
            return Curve(cp)  # Rational Bezier with all weights equal to 1.
        suction = [piece(a, upper, ts, thick_tan), piece(upper, throat, thick_tan, throat_tan),
                   piece(throat, b, throat_tan, us)]
        pressure = [piece(d, lower, tp, thick_tan), piece(lower, e, thick_tan, up)]
    else:
        raise ValueError(f'Unknown method: {method}')
    def contour(suction, pressure):
        return suction + rear_arc + [v.reverse() for v in pressure[::-1]] + front_arc

    if method == 'Wang':
        def thickness_error(blend):
            poly = Polygon(trace(contour(*wang_sides(blend))))
            return 2*maximum_inscribed_circle(poly, tolerance=.00005).length-p['max_thickness_mm']
        upper = 1.
        if thickness_error(0.) > 0:
            # A change in the cascade angles can put the fair curve above the
            # prescribed thickness. Shorten suction handles and lengthen
            # pressure handles until the target is bracketed on a valid ring.
            full_front = controls(a, throat, ts, throat_tan, (.27, .27))
            full_pressure = controls(d, e, tp, up, (.94, .94))
            for upper in np.linspace(.025, 1., 40):
                poly = Polygon(trace(contour(*wang_sides(upper))))
                if not poly.is_valid:
                    raise ValueError(f"Wang: no simple profile brackets the thickness of {p['row']}/{p['section']}")
                if thickness_error(upper) <= 0:
                    break
        blend = brentq(thickness_error, 0., upper, xtol=1e-7)
        suction, pressure = wang_sides(blend)
    return contour(suction, pressure)


def check_profile(method, p, curves):
    poly = Polygon(trace(curves, 320))
    gap = poly.distance(translate(poly, yoff=p['pitch_mm']))
    diameter = 2*maximum_inscribed_circle(poly,tolerance=.00005).length
    if not poly.is_valid or abs(gap-p['throat_mm'])>.002 or abs(diameter-p['max_thickness_mm'])>.002:
        raise ValueError(f"Geometry check failed for {method}, {p['row']}, {p['section']}")
    return [method, p['row'], SECTION_NAMES[p['section']//2], p['throat_mm'], gap,
            p['max_thickness_mm'], diameter]
