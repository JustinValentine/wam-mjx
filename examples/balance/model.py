"""The pole, its gimbal and the mount, added to the follower's MJCF.

Pole: a 6061 aluminium tube, 20 mm OD x 1.5 mm wall, 1.0 m long (0.235 kg), held in a
clamp 10 mm above the pivot. Two 20 mm retro-reflective spheres (10 g each, with their
posts) at 0.40 m and at the top cap (1.01 m) are what the stereo camera sees.

Pivot: a small two-axis gimbal on a short post at the end of the tool, on the J7 axis
0.17 m out from DH frame 7. The pole stands along tool +y (as the juggling cup's axis
does), so the wrist holds tool z horizontal with the elbow bent, well inside J6's range.
On the J7 axis the pivot's force has no lever about J7 (kp 8 N m/rad, the softest joint);
0.08 m above it, the first layout, J7 and J1 rang at 4-5 Hz on arms with a long command
delay. Outer axis tool x (joint gx), inner axis tool z (joint gy), both +-0.8 rad (the
gimbal's own stops). Its friction is a Coulomb torque (frictionloss)
plus a viscous term on each axis; both are randomised per arm.

Mount: an aluminium plate on the tool face, a post up the J7 axis and the gimbal's
lower yoke, 0.22 kg welded to the tool. The tool keeps its calibrated 1.18 kg inertial (the
mount bolts on the existing tool), so the arm carries 1.18 + 0.22 + 0.315 kg (gimbal cross and pole).

build(pivot=False) is the nominal load for the inverse dynamics: the mount, and the pole as a
point mass at the pivot (a free pole passes only a force to the pivot; a welded one would
put 0.1 N m per m/s^2 of hand acceleration on J7 and J5 that the real pivot never asks for).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '..', '..')))
from wam_sim import mjcf  # noqa: E402

PIVOT_Y, PIVOT_Z = 0.0, 0.17    # pivot in DH frame 7, m (on the J7 axis); the pole stands along tool +y
MOUNT_Z = 0.12                  # the mount's plate in DH frame 7, m: on the face of the gripper
TOOL = None                     # what is on the flange beyond the F/T sensor: the arm's calibrated tool (the gripper)
TUBE_R, TUBE_LO, TUBE_LEN, TUBE_M = 0.010, 0.010, 1.0, 0.235   # TUBE_M per metre
MARKERS = (0.40, 1.01)          # marker centres above the pivot, m (1 m tube)
MARKER_M, MARKER_R = 0.010, 0.010
YOKE_M, CROSS_M, MOUNT_M = 0.040, 0.020, 0.22
# WAM_POLE_MOUNT=bare: the gripper is off and the gimbal sits on the sensor's face, its bearing WAM_POLE_PIVOT_Z
# (0.05 m) out. Beyond the sensor there is then the pole and about 0.1 kg of bearings (mount 0.04, cross 0.02,
# the pole's own yoke 0.04) and the sensor's outer plate (0.02).
MOUNT = os.environ.get('WAM_POLE_MOUNT', 'gripper')
if MOUNT == 'bare':
    PIVOT_Z, MOUNT_Z, MOUNT_M = float(os.environ.get('WAM_POLE_PIVOT_Z', 0.05)), 0.0, 0.04
    TOOL = dict(m=0.02, c=np.zeros(3), I=np.diag([1e-5, 1e-5, 1.6e-5]), h=0.004)
else:
    assert MOUNT == 'gripper', MOUNT
LIMIT = 0.8                     # gimbal stops, rad
# top weight: steel slug 44 mm x 25 mm (0.30 kg) clamped just under the top marker. It raises the
# pole's gravity torque about 3x (pivot friction matters less), slows the fall (l_e up) and roughly
# doubles the pivot force per degree of tilt.
TOP_M, TOP_R, TOP_HH, TOP_BELOW = 0.30, 0.022, 0.0125, 0.03   # kg, radius, half-height, centre below the top cap, m
# pivot friction, per axis: nominal and the randomised range (Coulomb N m, viscous N m s/rad)
FRICTION = 0.004
DAMPING = 2e-4
FRICTION_RANGE = (0.001, 0.015)
DAMPING_RANGE = (0.0, 1e-3)


def markers(length=TUBE_LEN):
    """Marker heights above the pivot for a tube of this length (0.4 of it, and the top cap)."""
    return (0.40 * length, TUBE_LO + length)


def _tube_inertia(length, tube=TUBE_M):
    ro, ri = TUBE_R, TUBE_R - 0.0015
    mt = tube * length
    It = mt * (3 * (ro ** 2 + ri ** 2) + length ** 2) / 12
    Ia = mt * (ro ** 2 + ri ** 2) / 2
    return mt, It, Ia


def pole_xml(pivot=True, friction=FRICTION, damping=DAMPING, length=TUBE_LEN, top=TOP_M, free_axis=False,
             tube=TUBE_M, marker=MARKER_M):
    """Bodies inside the tool body (frame = DH frame 7). The gimbal body's z is tool +y.
    free_axis: the swing-up gimbal. The axis along the post (tool z: the pole swings sideways about
    it, joint gy) is a bearing without stops and is the OUTER axis; it carries a fork with the limited
    axis (gx, tilting the pole toward the arm) inside. The other order would lock: with the limited
    axis outside, a pole passing horizontal lies along it, spins about its own length and slams the
    stops.
    top, tube, marker: the top weight (kg), the tube (kg per metre) and each marker (kg; 0 for a pole
    without them, as the force-only balance uses)."""
    mt, It, Ia = _tube_inertia(length, tube)
    MK = markers(length)
    if not pivot:
        return '\n'.join(pole_xml(True, length=length, top=top, tube=tube, marker=marker).split('\n')[:6]) + (
            '\n<body name="pole_point" pos="0 %g %g"><inertial pos="0 0 0" mass="%g" diaginertia="1e-7 1e-7 1e-7"/></body>'
            % (PIVOT_Y, PIVOT_Z, YOKE_M + mt + 2 * marker + CROSS_M + top))
    def j(name, ax):
        if not pivot:
            return ''
        lim = 'limited="false"' if (free_axis and name == 'gy') else 'range="%g %g"' % (-LIMIT, LIMIT)
        return '<joint name="%s" axis="%s" %s frictionloss="%g" damping="%g"/>' % (name, ax, lim, friction, damping)
    vis = 'contype="0" conaffinity="0" group="1"'
    tube_c = TUBE_LO + length / 2
    s = []
    s.append('<body name="mount" pos="0 0 %g">'
             '<inertial pos="0 0 0.02" mass="%g" diaginertia="%g %g %g"/>'
             % ((MOUNT_Z, MOUNT_M) + tuple(np.array([2.2e-4, 2.2e-4, 1.6e-4]) * MOUNT_M / 0.22)))
    s.append('<geom name="plate" type="cylinder" size=".04 .005" pos="0 0 .005" rgba=".75 .76 .78 1" %s/>' % vis)
    s.append('<geom name="post" type="box" size=".012 .012 .012" pos="0 0 .022" rgba=".75 .76 .78 1" %s/>' % vis)
    s.append('<geom name="yoke_lo" type="box" size=".006 .014 .016" pos="0.016 0 %g" rgba=".3 .3 .32 1" %s/>' % (PIVOT_Z - MOUNT_Z, vis))
    s.append('<geom name="yoke_lo2" type="box" size=".006 .014 .016" pos="-0.016 0 %g" rgba=".3 .3 .32 1" %s/>' % (PIVOT_Z - MOUNT_Z, vis))
    s.append('</body>')
    outer, inner = (('gy', '0 1 0'), ('gx', '1 0 0')) if free_axis else (('gx', '1 0 0'), ('gy', '0 1 0'))
    s.append('<body name="gimbal" pos="0 %g %g" quat="0.70710678 -0.70710678 0 0">%s' % (PIVOT_Y, PIVOT_Z, j(*outer)))
    s.append('<inertial pos="0 0 0" mass="%g" diaginertia="2e-6 2e-6 2e-6"/>' % CROSS_M)
    s.append('<geom name="cross" type="cylinder" size=".005 .012" quat="0.7071 0 0.7071 0" rgba=".3 .3 .32 1" %s/>' % vis)
    s.append('<body name="pole">%s' % j(*inner))
    # inertial: yoke at +2 cm, tube, markers (explicit, so the visual geoms carry no mass)
    zt = TUBE_LO + length - TOP_BELOW
    m = YOKE_M + mt + 2 * marker + top
    c = (YOKE_M * 0.02 + mt * tube_c + marker * sum(MK) + top * zt) / m
    It_top = top * (3 * TOP_R ** 2 + (2 * TOP_HH) ** 2) / 12
    Ixx = (It + mt * (tube_c - c) ** 2 + YOKE_M * (0.02 - c) ** 2 + sum(marker * (z - c) ** 2 for z in MK)
           + It_top + top * (zt - c) ** 2 + 1e-6)
    Izz = Ia + top * TOP_R ** 2 / 2 + 1e-6
    s.append('<inertial pos="0 0 %.6f" mass="%.6f" diaginertia="%.9g %.9g %.9g"/>' % (c, m, Ixx, Ixx, Izz))
    s.append('<geom name="yoke_up" type="cylinder" size=".014 .016" pos="0 0 .02" rgba=".3 .3 .32 1" %s/>' % vis)
    s.append('<geom name="tube" type="cylinder" size="%g %g" pos="0 0 %g" rgba=".78 .79 .81 1" %s/>'
             % (TUBE_R, length / 2, tube_c, vis))
    if top > 0:
        g = (top / TOP_M) ** (1 / 3)                   # drawn as steel of this mass (the inertia keeps the slug's size)
        s.append('<geom name="top_weight" type="cylinder" size="%g %g" pos="0 0 %g" rgba=".25 .26 .28 1" %s/>' % (TOP_R * g, TOP_HH * g, zt, vis))
    for k, z in enumerate(MK):
        if marker > 0:
            s.append('<geom name="marker%d" type="sphere" size="%g" pos="0 0 %g" rgba=".95 .95 .9 1" %s/>' % (k, MARKER_R, z, vis))
        s.append('<site name="marker%d" pos="0 0 %g" size=".004"/>' % (k, z))
    s.append('<site name="pivot" pos="0 0 0" size=".004"/>')
    s.append('</body></body>')
    return '\n'.join(s)


def build(meshes=False, elastic=False, pivot=True, friction=FRICTION, damping=DAMPING, length=TUBE_LEN, top=TOP_M,
          free_axis=False, tube=TUBE_M, marker=MARKER_M):
    kw = dict(elastic=True) if elastic else {}
    return mjcf.build(meshes=meshes, tool_extra=pole_xml(pivot, friction, damping, length, top, free_axis, tube, marker),
                      tool=TOOL, **kw)


def with_ft(xml):
    """The model with the wrist's force sensor: the force between link 7 and all beyond DH frame 7 (sensordata[:3],
    tool axes), and the accelerometer inside it (sensordata[3:6]: acceleration less gravity, tool axes)."""
    xml = xml.replace('<site name="flange" size=".005"/>', '<site name="flange" size=".005"/><site name="ft" size=".004"/>', 1)
    return xml.replace('</mujoco>', '  <sensor><force name="ft_f" site="ft"/><accelerometer name="ft_a" site="ft"/></sensor>\n</mujoco>')


def beyond_sensor(**pole):
    """What the sensor carries besides the pole: mass of the tool, the mount and the gimbal's cross, kg."""
    import mujoco
    m = mujoco.MjModel.from_xml_string(build(**pole))
    return float(sum(m.body_mass[m.body(n).id] for n in ('tool', 'mount', 'gimbal')))


def pole_params(length=TUBE_LEN, top=TOP_M, tube=TUBE_M, marker=MARKER_M):
    """Mass, first moment about the pivot (m l_c) and inertia about a pivot axis (I_p), from the
    built body; and l_e = I_p / (m l_c), the equivalent simple-pendulum length."""
    import mujoco
    m = mujoco.MjModel.from_xml_string(build(length=length, top=top, tube=tube, marker=marker))
    b = m.body('pole')
    mass = float(m.body_mass[b.id])
    lc = float(m.body_ipos[b.id][2])
    Ip = float(m.body_inertia[b.id][0]) + mass * lc ** 2
    return dict(m=mass, lc=lc, mlc=mass * lc, Ip=Ip, le=Ip / (mass * lc))


if __name__ == '__main__':
    L = float(sys.argv[1]) if len(sys.argv) > 1 else TUBE_LEN
    p = pole_params(L)
    g = 9.81
    print('pole: m %.3f kg, l_c %.3f m, I_p %.4f kg m^2, l_e %.3f m, unstable pole %.2f rad/s (%.2f Hz), '
          'time to double %.0f ms' % (p['m'], p['lc'], p['Ip'], p['le'], (g / p['le']) ** 0.5,
                                      (g / p['le']) ** 0.5 / 2 / np.pi, 1e3 * np.log(2) / (g / p['le']) ** 0.5))
    print('added at the tool: mount %.2f + gimbal cross %.2f + pole %.3f = %.3f kg'
          % (MOUNT_M, CROSS_M, p['m'], MOUNT_M + CROSS_M + p['m']))
