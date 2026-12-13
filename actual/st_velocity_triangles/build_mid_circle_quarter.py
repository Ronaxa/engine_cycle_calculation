"""Middle rotor section fitted to an inscribed circle at 40% axial width."""

from pathlib import Path

import ezdxf
from ezdxf import zoom
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from shapely import maximum_inscribed_circle
from shapely.affinity import translate
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points

from build_sheet_46900 import add_contour, read_verified_dxf
from build_sheet_axial import sections_for_axial_case
from build_two_parabola_trial import TRIAL_PARAMETERS, build_geometry, measure, serialize
from profiles import Curve, trace, unit

X_FRACTION, DIAMETER = .40, 1.77
CENTER_OFFSET = -1.0701557286909662
# Exponential polynomial coefficients in the Bernstein basis.
SUCTION = [0.15269602109405478, 0.612575773588753, -0.12579815017567617, 6.233614425127872, -10.50172564920322, 22.52640888023198, -17.844090093426328, 11.147053498123583, -6.173005168354211, -1.2959513123224247, -4.006574697255592, -5.335500188593527, -6.89138568816994]
PRESSURE = [-0.40909372591981596, -0.4805390182780897, -0.39230756336356015, -0.23160234891883283, -1.0507587670470266, -2.4200342150918583, -0.07914449410431641, -4.937177480486133, -1.2038491166024616, -4.039219165286361, -4.847225566700899, -6.012055775576382, -7.201897614288315]
STEM = "ST_53272_Z48_mid_circle_40pct_exp"


def view(points):
    axial, circumferential = np.asarray(points).T
    return np.stack((-circumferential, -axial), axis=-1)


def fit_wall(first, last, ordinates):
    start, end = first[0], last[-1]
    wall = Curve(np.column_stack((np.linspace(start[0], end[0], len(ordinates)), ordinates)))
    np.testing.assert_allclose(wall.points[[0, -1]], [start, end], atol=1e-10)
    adjoining = (first[1]-start, end-last[-2])
    for step, tangent in zip(np.diff(wall.points, axis=0)[[0,-1]], adjoining):
        np.testing.assert_allclose(unit(step), unit(tangent), atol=1e-9)
    curvature_trace = Curve(np.diff(wall.points[:,1], n=2)[:,None])
    assert np.max(curvature_trace.trace(np.linspace(0, 1, 2001))) < 0
    return wall


def exponential_wall(start, end, coeff, speed, sign, radius):
    """Axial x is quadratic. Circumferential y is a sum of exponentials.
    Project onto four CAD splines with exact endpoint jets at the nose.
    """
    from scipy.special import comb
    def basis(t, degree):
        i = np.arange(degree+1)
        return comb(degree,i)*t[:,None]**i*(1-t[:,None])**(degree-i)
    n = 10
    t = np.linspace(0,1,4001)
    rate = .55
    h = np.expm1(rate*t)/np.expm1(rate)
    y = basis(h,len(coeff)-1)@coeff
    x = start[0]+speed*t+(end[0]-start[0]-speed)*t**2
    exact = np.column_stack((x,y))
    m = len(coeff)-1
    h0 = rate/np.expm1(rate)
    d = np.array([speed,m*(coeff[1]-coeff[0])*h0])
    dd = np.array([2*(end[0]-start[0]-speed),
                   m*(m-1)*np.diff(coeff,2)[0]*h0**2+rate*d[1]])
    tail = np.array([2*(end[0]-start[0])-speed,m*(coeff[-1]-coeff[-2])*h0*np.exp(rate)])
    from scipy.special import comb
    def jet(u):
        z = np.expm1(rate*u)/np.expm1(rate)
        dz = h0*np.exp(rate*u)
        def val(c):
            return (basis(np.array([z]),len(c)-1)@c)[0]
        acc = end[0]-start[0]-speed
        return np.array([[start[0]+u*(speed+u*acc),val(coeff)],
                         [speed+2*u*acc,m*dz*val(np.diff(coeff))],
                         [2*acc,m*(m-1)*dz**2*val(np.diff(coeff,2))+rate*m*dz*val(np.diff(coeff))]])
    np.testing.assert_allclose((d[0]*dd[1]-d[1]*dd[0])/np.linalg.norm(d)**3,sign/radius,atol=1e-8)
    pieces=[]
    for i in range(4):
        u,v=i/4,(i+1)/4
        cp=np.zeros((n+1,2))
        for arr,loc,step in [(cp,u,.25),(cp[::-1],v,-.25)]:
            pos,vel,acc=jet(loc)
            arr[0]=pos
            arr[1]=pos+step*vel/n
            arr[2]=2*arr[1]-pos+step**2*acc/(n*(n-1))
        mat=basis(t[::4],n)
        target=exact[i*1000:i*1000+1001]
        cp[3:-3]=np.linalg.lstsq(mat[:,3:-3],target-mat@cp,rcond=None)[0]
        error=np.linalg.norm(mat@cp-target,axis=1).max()
        assert error<1e-5,error
        pieces.append(Curve(cp))
    return pieces


def build_quarter_section(row, section_index, suction_ordinates, pressure_ordinates):
    previous, _ = build_geometry(row, TRIAL_PARAMETERS[section_index])
    if section_index == 1:
        from profiles import Arc
        edge = previous[5]
        start = np.deg2rad(-105.)
        nose = Arc(edge.center,edge.radius,start,edge.end)
        lower_start = edge.center+edge.radius*np.array([np.cos(start),np.sin(start)])
        upper = exponential_wall(previous[0].points[0],previous[1].points[-1],
                                 suction_ordinates,1.6,-1,edge.radius)
        lower = exponential_wall(lower_start,previous[4].points[0],
                                 pressure_ordinates,2.4,1,edge.radius)
        return [*upper,*previous[2:4],*[w.reverse() for w in reversed(lower)],nose,previous[6]],previous
    upper = fit_wall(previous[0].points, previous[1].points, suction_ordinates)
    pressure = previous[4].reverse().points
    lower = fit_wall(pressure, pressure, pressure_ordinates)
    return [upper, *previous[2:4], lower.reverse(), *previous[5:]], previous


def render_section(section_index, title, diameter, center_offset, suction_ordinates,
                   pressure_ordinates, stem):
    sections, _, _ = sections_for_axial_case()
    row = sections[3+section_index]["row"]
    pitch, width = row["pitch_mm"], row["ba_mm"]
    curves, previous = build_quarter_section(row, section_index, suction_ordinates, pressure_ordinates)
    old = measure(row, previous)
    upper, lower = (curves[2], curves[7].reverse()) if section_index==1 else (curves[0], curves[3].reverse())

    outline = trace(curves, 3000)
    profile = Polygon(outline)
    adjacent = translate(profile, yoff=pitch)
    assert profile.is_valid and not profile.intersects(adjacent)
    gap = profile.distance(adjacent)
    np.testing.assert_allclose(gap, old["gap"], atol=1e-4, rtol=0)
    np.testing.assert_allclose(profile.bounds[2]-profile.bounds[0], width, atol=1e-8)
    gap_ends = np.array([p.coords[0] for p in nearest_points(profile, adjacent)])
    fraction = X_FRACTION if section_index == 1 else .25
    x = fraction*width
    center = Point(x, center_offset)
    radius = diameter/2
    assert profile.covers(center)
    np.testing.assert_allclose(center.distance(profile.boundary), radius, atol=1e-6, rtol=0)
    contact = []
    for wall in (upper, lower):
        line = LineString(wall.trace(np.linspace(0, 1, 5001)))
        point = nearest_points(center, line)[1]
        np.testing.assert_allclose(center.distance(point), radius, atol=1e-6, rtol=0)
        contact.append(point.coords[0])
    mic = maximum_inscribed_circle(profile, tolerance=1e-5)
    print(f"width={width:.6f}; x={x:.6f}; gap={gap:.6f}; area={profile.area:.5f}; "
          f"Dmax={2*mic.length:.6f}; contacts={contact}")

    fig, ax = plt.subplots(figsize=(7.8, 6), layout="constrained")
    fig.suptitle(f"РК СТ · {title}", fontsize=17)
    ax.set_title(f"Центр окружности на {fraction:.0%} осевой ширины от входа", fontsize=10)
    ax.plot(*view(adjacent.exterior.coords).T, lw=1.5, color="#1e293b")
    if section_index == 1:
        baseline = [Curve(np.array([[0.02848405250547348, 0.152696021094068], [1.0053154489895584, 2.679863316459004], [1.9821468454736435, -0.8637420926860415], [2.9589782419577286, 7.334049039379139], [3.9358096384418135, -4.881368312955199], [4.912641034925898, 2.511921936740414], [5.889472431409984, -3.6512777233119516], [6.866303827894068, -2.4893174542657412], [7.843135224378154, -4.329152644149268], [8.819966620862239, -5.569455606959392], [9.796798017346324, -6.891385688169939]])), *previous[2:4],
                    Curve(np.array([[9.405273603053486, -7.201897614288315], [8.52512296909151, -6.166716930298136], [7.644972335129536, -5.131636246307957], [6.764821701167561, -4.1517086154386424], [5.884671067205586, -2.7775701040160414], [5.00452043324361, -2.596083570368327], [4.124369799281635, -3.016889482976023], [3.2442191653196604, -0.6413143788641417], [2.364068531357685, -1.9830179591710624], [1.4839178973957097, 0.03066924472663], [0.6037672634337347, -0.383257276541413]])), *previous[5:]]
        before = trace(baseline,1500)
    else:
        before = old["polygon"].exterior.coords
    ax.plot(*view(before).T, "--", lw=1.2,
            color="#a6a6a6", label="Прежний контур")
    ax.plot(*view(profile.exterior.coords).T, lw=1.7, color="#1e293b", label="Новые обводы")
    ax.axhline(-x, color="#285dba", lw=.9, linestyle=":", alpha=.65)
    ax.add_patch(Circle(view(center.coords[0]), radius, fc="none", ec="#285dba", lw=1.4))
    ax.scatter(*view([center.coords[0], *contact]).T, color="#285dba", s=14, zorder=5)
    dimensions = f"Ø{diameter:.2f} мм\ny = {x:.2f} мм".replace(".", ",")
    ax.annotate(dimensions, xy=view(center.coords[0]), xytext=(3.25, -1.45),
                fontsize=10, color="#285dba",
                arrowprops=dict(arrowstyle="-", color="#285dba"))
    ax.plot(*view(gap_ends).T, color="#228268", lw=1.7,
            label=f"Горло {gap:.3f} мм".replace(".", ","))
    ax.set_aspect("equal")
    ax.set_ylim(-width-.35, .4)
    ax.axis("off")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, -.11), ncols=3, frameon=False, fontsize=9)
    output = Path(__file__).with_name(stem)
    fig.savefig(output.with_suffix(".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)

    cad = ezdxf.new("R2010", units=4)
    model = cad.modelspace()
    for layer in ("PROFILE", "CIRCLE", "CONTACT", "THROAT"):
        cad.layers.new(layer)
    expected = []
    for offset in (0., pitch):
        expected.extend(add_contour(model, dict(curves=serialize(curves)),
                                    lambda pts: view(np.asarray(pts)+[0., offset]), -1, "PROFILE"))
    model.add_circle(view(center.coords[0]), radius, dxfattribs={"layer": "CIRCLE"})
    for point in contact:
        model.add_point(view(point), dxfattribs={"layer": "CONTACT"})
    model.add_line(*view(gap_ends), dxfattribs={"layer": "THROAT"})
    zoom.extents(model)
    cad.saveas(output.with_suffix(".dxf"))
    read_verified_dxf(output.with_suffix(".dxf"), expected)


def main():
    render_section(1, "среднее сечение", DIAMETER, CENTER_OFFSET, SUCTION, PRESSURE, STEM)


if __name__ == "__main__":
    main()
