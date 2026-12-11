from argparse import ArgumentParser

import numpy as np

from build_sheet_46900 import build_sections, export_sheet, load_velocity_case, rotor_design_step
from wang_46900 import Curve, cross, rotor_profile

# Axial width, trailing-edge offset, throat tangent, inlet radius and wedge,
# followed by the four Bézier handle fractions.
PROFILES = (
    (9.8, -9.141315841, -57.547175771, .366, 25.301347246, (.879267649, .573027887, .601209023, .232629012)),
    (10.6, -11.714463348, -56.879228144, .366, 41.764983050, (.845427664, .656079346, .801511694, .838866582)),
    (11.4, -22.969836835, -71.828935539, .366, 37.486539022, (.389588212, .873113999, .822509501, .258704901)),
    (11.1, -5.351322703, -40.424389403, .52, 27.362709538, (.792632333, .882309521, .152640343, .763843442)),
    (9.7, -6.338900996, -53.925559547, .46, 46.584538285, (.261317328, .860646865, .498481456, .797730041)),
    (8.25, -7.808512994, -47.941776921, .39, 27.756145233, (.909716575, .853347785, .831415548, .861891917)),
)
OUTLET_WEDGES = (4.16, 2.66, 2.13, 2., 5., 5.)

# Profile widths and edge positions for the axial exit design.
ROTOR_PROFILES = (
    (11.89, -4.92121634, -37.34264784, .44891288, 43.18760430,
     (.93407107, .70417605, .86246219, .24369481)),
    (9.845736, -6.24982190, -46.56686883, .36876775, 32.13705252,
     (.94350903, .75268997, .53325863, .64404599)),
    (8.441750, -7.811420, -59.354241, .283403, 44.975751,
     (.456277, .335879, .553153, .764954)),
)
ROTOR_OUTLET_WEDGES = (.50000021, 3.18356076, 3.086002)
FRONT_SURFACE_OFFSETS = (
    (-1.49999138, -.93592505, 1.07950088, .03693305,
     -.46533449, -.13770352, -1.38254832, 1.79423905, -1.95380363),
    (.01464516, .02023578, .01753136, .00681436,
     .12173811, .07795073, .05417053, .03970330, .03053002),
)
ROOT_CIRCLE_STATION = 3.15
# Wang construction with cubic pressure and forward suction surfaces.
WANG_ROOT_PROFILE = (
    11.89, -5.72093179, -31.64937070, 1.00141185, 45.31204828,
    (.60148011, .98852980, .16541086, .11473656),
)
WANG_ROOT_OUTLET_WEDGE = 3.01927574


def check_aft_curvature(section):
    """Check that the flowwise tangents keep turning in one direction aft of midchord."""
    axial_midpoint = section["row"]["ba_mm"]/2
    params = np.linspace(0, 1, 2001)
    for index in (0, 1, 4):
        points = np.asarray(section["curves"][index]["points_mm"])
        if index == 4:
            points = points[::-1]
        degree = len(points)-1
        axial = Curve(points).trace(params)[:, 0]
        first = Curve(degree*np.diff(points, axis=0)).trace(params)
        second = Curve(degree*(degree-1)*np.diff(points, n=2, axis=0)).trace(params)
        curvature = cross(first, second)/np.linalg.norm(first, axis=1)**3
        assert np.all(curvature[axial >= axial_midpoint] <= 1e-6)


def sections_for_axial_case(*, previous=False, wang_root=False):
    inlet, outlet = load_velocity_case(axial=True)
    np.testing.assert_array_equal(outlet["c2u"], 0.)
    assert np.all(outlet["c2a"] > 0)
    reference = build_sections(*load_velocity_case(), 48)
    sections = []
    profiles = PROFILES if previous else PROFILES[:3] + ROTOR_PROFILES
    wedges = OUTLET_WEDGES if previous else OUTLET_WEDGES[:3] + ROTOR_OUTLET_WEDGES
    if wang_root:
        profiles = profiles[:3] + (WANG_ROOT_PROFILE,) + profiles[4:]
        wedges = wedges[:3] + (WANG_ROOT_OUTLET_WEDGE,) + wedges[4:]
    for i, (base, profile, wedge) in enumerate(zip(reference, profiles, wedges)):
        k = i % 3
        stator = i < 3
        width, offset, tangent, radius, inlet_wedge, handles = profile
        row = dict(base["row"])
        entry_angle = row["angle_in_deg"] if stator else inlet["beta1"][k]
        exit_angle = inlet["alpha1"][k] if stator else outlet["beta2"][k]
        row.update(beta1=entry_angle, beta2=exit_angle, angle_in_deg=entry_angle,
                   angle_out_deg=exit_angle, target_gap_mm=row["pitch_mm"]*np.sin(np.deg2rad(exit_angle)))
        refinement = {}
        if i in (3, 4) and not previous and not (i == 3 and wang_root):
            refinement = dict(surface_offsets=FRONT_SURFACE_OFFSETS[k])
            if i == 3:
                refinement["circle_station"] = ROOT_CIRCLE_STATION
        section = rotor_profile(
            {"row": row}, (offset, tangent, handles), wedge, axial_width=width,
            leading_radius=radius, inlet_wedge=inlet_wedge, require_overlap=not stator,
            **refinement,
        )
        if i in (3, 4) and not previous:
            check_aft_curvature(section)
        if not stator:
            result = section["row"]
            result["step_opt"] = rotor_design_step(result)
            print(f"{result['section']}: перекрытие {result['overlap_mm']:.3f} мм")
        sections.append(section)
    assert np.all(np.diff([s["row"]["chord_mm"] for s in sections[3:]]) < 0)
    if not previous:
        for key in ("area_mm2", "max_thickness_mm"):
            assert np.all(np.diff([s["row"][key] for s in sections[3:]]) < 0)
        np.testing.assert_equal(sections[3]["row"]["ba_mm"], 11.89)
        assert sections[3]["row"]["max_thickness_mm"] > 1.95
        assert sections[4]["row"]["max_thickness_mm"] > 1.91
        if wang_root:
            assert sections[3]["row"]["area_mm2"] > 15.0
    return sections, inlet, outlet


def main():
    cli = ArgumentParser(description="Build the axial-exit A1 layout.")
    variants = cli.add_mutually_exclusive_group()
    variants.add_argument("--previous", action="store_true", help="Build the earlier rotor geometry.")
    variants.add_argument("--wang-root", action="store_true", help="Build the fuller cubic Wang root.")
    args = cli.parse_args()
    sections, inlet, outlet = sections_for_axial_case(previous=args.previous, wang_root=args.wang_root)
    stem = "ST_53272_sheet_1_A1_Z48_axial"
    if args.wang_root:
        stem += "_Wang_root_cubic"
    elif not args.previous:
        stem += "_Wang_1189_smooth"
    export_sheet(sections, inlet, outlet, stem, rpm=53272)


if __name__ == "__main__":
    main()
