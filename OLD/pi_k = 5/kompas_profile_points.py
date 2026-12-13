"""Build KOMPAS-3D spline point files from calculated blade sections.

Source: Turbinis-Curs, commit b815961, notebook
TVD_1CBK_2st_10000h-General-changes-wide2.ipynb, sections 2.1 and 7.
Profile coordinates and radii on input are in metres, flow angles in degrees.
Requires NumPy and SciPy.
"""

import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq


def _book_point_distance(point, line):
    """Exact distance/contact to a piecewise-linear curve, not nearest vertex."""
    v = line[1:]-line[:-1]
    vv = np.einsum('ij,ij->i', v, v)
    t = np.clip(np.einsum('ij,ij->i', point-line[:-1], v)/vv, 0., 1.)
    contacts = line[:-1]+t[:, None]*v
    d2 = np.einsum('ij,ij->i', contacts-point, contacts-point)
    j = int(np.argmin(d2))
    return math.sqrt(float(d2[j])), contacts[j]


def profile_flow_edges(profile):
    """Радиусы и центры кромок, направления потока и точки разделения в мм."""
    r_le, r_te = 1000 * np.array([profile['rLE'], profile['rTE']])
    nose, tail = 1000 * profile['suction'][[0, -1]]
    c_le, c_te = nose + [r_le, 0], tail - [r_te, 0]
    # На входе угол отсчитан от +y, на выходе от -y.
    theta = np.deg2rad([90 - profile['beta_in_flow'], profile['beta_out_actual_flow'] - 90])
    directions = np.column_stack((np.cos(theta), np.sin(theta)))
    split = np.stack((c_le - r_le * directions[0], c_te + r_te * directions[1]))
    return split, directions, theta, c_le, c_te, r_le, r_te


def flow_split_profile(profile):
    """Точные дуги кромок и параболы, от точки натекания до точки стока, в мм."""
    from scipy.interpolate import BSpline

    split, directions, theta, c_le, c_te, r_le, r_te = profile_flow_edges(profile)

    def angle(point, center):
        return np.arctan2(*(point - center)[::-1])

    def arc(center, radius, start, end):
        # Разбивка дуг на участки не длиннее 90°, положительные веса NURBS.
        angles = np.linspace(start, end, max(1, int(np.ceil(abs(end - start) / (np.pi / 2)))) + 1)
        for first, last in zip(angles[:-1], angles[1:], strict=True):
            t = np.array([first, (first + last) / 2, last])
            weights = np.array([1., np.cos((last - first) / 2), 1.])
            vertices = center + radius * np.column_stack((np.cos(t), np.sin(t))) / weights[:, None]
            yield vertices, weights

    front, rear = profile['controls']
    walls = {}
    for side, body in (('suction', (front, rear)), ('pressure', (profile['pressure_control'],))):
        body = [1000 * piece for piece in body]
        le_join = angle(body[0][0], c_le) % (2 * np.pi)
        te_join = angle(body[-1][-1], c_te)
        le_angle, te_angle = np.pi + theta[0], theta[1]
        between = ((le_join <= le_angle and te_join >= te_angle) if side == 'suction'
                   else (le_join >= le_angle and te_join <= te_angle))
        if not between:
            raise ValueError('Точка по вектору потока находится за пределами дуги кромки')

        pieces = [*arc(c_le, r_le, le_angle, le_join),
                  *((piece, np.ones(3)) for piece in body),
                  *arc(c_te, r_te, te_join, te_angle)]
        for first, second in zip(pieces[:-1], pieces[1:], strict=True):
            np.testing.assert_allclose(first[0][-1], second[0][0], rtol=0, atol=1e-8)
        controls = np.vstack([pieces[0][0][0], *(points[1:] for points, _ in pieces)])
        controls[[0, -1]] = split
        weights = np.concatenate(([1.], *(w[1:] for _, w in pieces)))
        knots = np.r_[np.zeros(3), np.repeat(np.arange(1, len(pieces)), 2), np.full(3, len(pieces))]
        homogeneous = np.column_stack((controls * weights[:, None], weights))
        curve = BSpline(knots, homogeneous, 2)
        values = curve(np.linspace(0, len(pieces), 32 * len(pieces) + 1))
        walls[side] = dict(controls=controls, weights=weights, knots=knots,
                           points=values[:, :2] / values[:, 2:])
    return walls, split, directions


def profile_mean_line(profile, split, directions):
    """Кубический сплайн с касательными по потоку на входе и выходе."""
    from scipy.interpolate import make_interp_spline

    sp, pr = (1000 * profile[side] for side in ('suction', 'pressure'))
    # В округлениях продолжаем среднюю линию по касательной потока.
    # В теле профиля берём точки равного расстояния до обеих поверхностей.
    length = split[1, 0] - split[0, 0]
    x_start = max(1000 * profile['rLE'] * 1.8, length * .05)
    x_end = max(1000 * profile['rTE'] * 2.5, length * .04)
    body_x = np.linspace(split[0, 0] + x_start, split[1, 0] - x_end, 65)

    def mid_y(x):
        lower, upper = sorted(np.interp(x, side[:, 0], side[:, 1]) for side in (sp, pr))

        def distance_difference(y):
            point = np.array([x, y])
            return _book_point_distance(point, sp)[0] - _book_point_distance(point, pr)[0]

        return brentq(distance_difference, lower, upper, xtol=1e-10)

    nodes = np.vstack((split[0], np.column_stack((body_x, [mid_y(x) for x in body_x])), split[1]))
    parameters = (nodes[:, 0] - split[0, 0]) / length
    tangents = length * directions / directions[:, :1]
    curve = make_interp_spline(parameters, nodes, k=3,
                               bc_type=([(1, tangents[0])], [(1, tangents[1])]))
    sample = (1 - np.cos(np.linspace(0, np.pi, 193))) / 2
    return curve(sample), curve


def export_kompas_section(profile, directory):
    """Write three X Y Z point files for one calculated section.

    The profile dictionary must contain rLE, rTE, suction, pressure,
    beta_in_flow, beta_out_actual_flow, controls (two quadratic control
    polygons for the suction side), and pressure_control (one for pressure).
    Output coordinates are in millimetres in the local XY plane, with Z = 0.
    """
    walls, split, directions = flow_split_profile(profile)
    camber_points, _ = profile_mean_line(profile, split, directions)

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for title, points in (
        ('Средняя линия', camber_points),
        ('Спинка', walls['suction']['points']),
        ('Корытце', walls['pressure']['points']),
    ):
        xyz = np.column_stack((points, np.zeros(len(points))))
        np.savetxt(directory / f'{title}.txt', xyz, fmt='%.9f')


def export_stage2_kompas(profiles, directory):
    """Export the six sections from the source notebook's PROFILES mapping.

    Pass the output directory that will contain the folder Точки профилей.
    Keys are (row, radial index), with rows СА2 and РК2 and indices 0, 2, 4.
    """
    directory = Path(directory) / 'Точки профилей'
    for row in ('СА2', 'РК2'):
        for index, name in ((0, 'Втулка'), (2, 'Среднее'), (4, 'Периферия')):
            export_kompas_section(profiles[row, index], directory / row.removesuffix('2') / name)
