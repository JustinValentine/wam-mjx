"""The MJCF of one arm: libbarrett's DH kinematics, the Barrett CAD meshes,
links 1-4 from the cable-model fit, the wrist and
the tool from the catalogue and the F/T tool calibration, and one fixed tendon
per motor carrying the motor's rotor inertia (armature) and its viscous
friction (damping), so both act in motor coordinates through the J2/J3
differential exactly as in the fit. The Jenkins elements and the offsets are
not MJCF: they are applied each step by wam_sim.friction.

Body link<i> is DH frame i-1 turned by q_i (the URDF link frame); the fit's
link i lives in DH frame i, so its inertial is moved into link<i>.

The model is in real units (newtons): unit = commanded / real torque divides
every fitted quantity, so a contact or a payload has its real weight, and the
actuators take the controller's commanded torque with gear 1/unit. The
catalogue wrist and the calibrated tool are real units already. Links 1-4 and
the rotors are re-solved so that the moving wrist and tool can be separate
bodies (wam_sim.complete); tests/test_identity.py checks both steps.

build(elastic=True) gives motors 1-4 their own DOFs (r1-r4, motor rad) and joins
them to J1-J4 by a spring and damper per joint (tendons e1-e4); the actuators
for J1-J4 then act on the motors (tendons a1-a4, TM^-T).
"""
import os

import numpy as np

from .arm import Arm, RANGES, dh, spatial, from_spatial, ROOT

MESHES = os.path.join(ROOT, 'models', 'meshes')
FOREARM_START = .073  # m along the last tube axis to the socket in the elbow casting
MESH = {1: [('shoulder_link_fine', (0, 0, 0), (0, 0, 0))],
        2: [('shoulder_pitch_link_fine', (0, 0, 0), (0, 0, 0))],
        3: [('upper_arm_link_fine', (0, 0, 0), (0, 0, 0))],
        4: [('elbow_link_fine', (0, 0, 0), (0, 0, 0)),
            ('forearm_link_fine', (-0.045, -FOREARM_START, 0), (np.pi / 2, 0, 0))],
        5: [('wrist_yaw_link_fine', (0, 0, 0.3), (0, 0, 0))],
        6: [('wrist_pitch_link_fine', (0, 0, 0), (0, 0, 0))],
        7: [('wrist_palm_link_fine', (0, 0, 0), (0, 0, 0))]}
BASE_BELOW = 0.346          # the URDF base is this far below DH frame 0
# The tool beyond the F/T sensor: mass and centre of mass are calibrated (ft_tool.conf); its
# inertia is not, so it is a solid cylinder of this radius and height about its centre of mass.
# The sensor's origin is taken at DH frame 7 (its own height is not known here).
TOOL_R, TOOL_H = 0.04, 0.12
G_FIT = 9.81       # the regressor's gravity, so the fit's (libbarrett's controller uses 9.805)


def _quat_rx(a):
    return np.array([np.cos(a / 2), np.sin(a / 2), 0.0, 0.0])


def _euler_quat(r):
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_euler('xyz', r).as_quat()
    return np.array([w, x, y, z])


def _f(v):
    return ' '.join('%.12g' % x for x in np.atleast_1d(v))


def _inertial(b):
    I = b['I']
    return '<inertial pos="%s" mass="%.12g" fullinertia="%s"/>' % (
        _f(b['c']), b['m'], _f([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]))


def tool_body(arm):
    m = arm.tool['m']
    return dict(m=m, c=arm.tool['c'],
                I=np.diag([m * (3 * TOOL_R ** 2 + TOOL_H ** 2) / 12] * 2 + [m * TOOL_R ** 2 / 2]))


def links(arm, unit=None, rotor=None, tool=None):
    """Mass, com and inertia of links 1-7 and the tool, each in its DH frame, real units,
    and the motor rotors (real units). Links 1-4 and the rotors are the physically
    consistent completion of the fit at this torque unit (wam_sim.complete); rotor: fix
    motors 1-4 at these values instead of solving for them."""
    from .complete import complete
    unit = arm.unit if unit is None else unit
    last = [tool_body(arm) if tool is None else tool]
    if arm.fit is None:                                     # not calibrated: Barrett's catalogue
        return arm.catalogue[:arm.dof] + last, dict(rotor=arm.rotor / arm.unit)
    c = complete(arm.name, (float(unit),) * 4, rotor=None if rotor is None else tuple(float(r) for r in rotor))
    wrist = [dict(m=b['m'], c=b['c'], I=b['I']) for b in arm.catalogue[4:arm.dof]]
    # (the completion is of the arm as it was identified, with its calibrated tool; tool: what is on the
    # flange in its place, dict(m, c, I))
    return list(c['links']) + wrist + last, c


def pseudo_inertia_min_eig(b):
    m, c, I = b['m'], b['c'], b['I']
    L = I + m * (c @ c * np.eye(3) - np.outer(c, c))
    h = m * c
    S = 0.5 * np.trace(L) * np.eye(3) - L
    J = np.block([[S, h[:, None]], [h[None, :], np.array([[m]])]])
    return float(np.linalg.eigvalsh(J).min())


def drive_damping(K, rotor, ratio, TM):
    """Joint-space damping (N m s/rad) giving this ratio of critical for each joint's reflected
    rotor (sum_m TM[m, j]^2 Ia_m) on stiffness K. numpy or jax."""
    return 2.0 * ratio * (K * ((TM ** 2).T @ rotor)) ** 0.5


# MuJoCo's dry friction is a soft constraint: with its default settings a light motor creeps under it
# like a damper until it moves at about 0.5 rad/s. These make it reach its level by about 0.003 rad/s.
DRY = 'solreffriction="%g 1" solimpfriction="0.99 0.99 0.001"'


def build(name='slax', unit=None, base_pos=(0, 0, 1.0), wrist_rotor=None, wrist_visc=(0.0, 0.0, 0.0),
          timestep=0.0005, extra_worldbody='', extra_assets='', meshes=True, tool_extra='',
          elastic=False, stiffness=None, damping_ratio=None, rotor=None, stock=False, tool=None, meshdir=MESHES,
          tilt=None, payload=None, ft=False, wrist_friction=None, coulomb=False,
          stop=None):
    """The arm's MJCF as a string. Every default comes from arms/<name>/arm.json.
    unit: commanded / real torque (the actuators' gear is 1/unit).
    wrist_rotor, wrist_visc: J5-J7 motors (kg m^2, N m s/rad at the motor), not identified.
    extra_worldbody / extra_assets: MJCF added to the world (e.g. a free ball); tool_extra: MJCF
    added inside the tool body, whose frame is DH frame 7 (e.g. a cup).
    elastic: motors 1-4 as rotor DOFs r1-r4 on joint-space springs (stiffness, N m/rad, scalar or
    per joint J1-J4). rotor: motor 1-4 rotors, links 1-4 completed with them (default: rigid,
    solved by the completion; elastic, the arm's motor_rotor on all four).
    tool: dict(m, c, I[, h]) in place of the calibrated tool beyond the F/T sensor (the gripper), e.g. a bare
    flange; h is the height its cylinder is drawn with.
    stock: the arm as libbarrett ships it, for comparison: catalogue inertias for links 1-7, no
    motor 1-4 rotors or viscous friction (use with unit=1 and no friction; rigid only).
    meshdir: where the STL files are (written into the MJCF as is).
    tilt: (gx, gy), gravity's horizontal part in the base frame, m/s^2, for a base that is not level
    (default: the arm's "base_tilt", else level). libbarrett's gravity compensation still assumes level.
    stop: time constant of the joint limits, s (default: MuJoCo's 0.02, which a motor on a spring pushes
    0.1-0.3 rad past; 0.005 holds within 5 mrad).
    wrist_friction: dict(coulomb=(3,), viscous=(3,), joint=(2,)): motors 5-7, commanded N m and
    N m s/rad at the motor, and the joint side of the J5/J6 cable differential, commanded N m at J5
    and J6 (experiments/analyse_wrist.py; default: the arm's "wrist_friction", else none). The dry
    parts are MuJoCo's own friction (frictionloss) on the motors' tendons and on the joints, so they
    are in the plain MJCF too.
    coulomb: also give motors 1-4 and joints J2, J3 MuJoCo's dry friction at the sliding level of the
    fit's friction elements, for use without wam_sim.Sim (which adds the elements themselves: do not
    use both). It has the level but not the elements' gradual rise after a reversal.
    payload: (kg, x, y, z), a point mass carried at that place in the tool frame (DH frame 7).
    ft: add the wrist's force/torque sensor and its accelerometer as MuJoCo sensors at DH frame 7
    (sensordata: force 3, torque 3 between link 7 and all beyond it; acceleration less gravity 3)."""
    arm = Arm(name)
    unit = arm.unit if unit is None else unit
    wrist_rotor = arm.wrist_rotor if wrist_rotor is None else wrist_rotor
    stiffness = arm.stiffness if stiffness is None else stiffness
    damping_ratio = arm.damping_ratio if damping_ratio is None else damping_ratio
    n = arm.dof
    if elastic and rotor is None:
        rotor = (arm.motor_rotor,) * 4
    L, comp = links(arm, unit, rotor, tool)
    tool_h = (TOOL_H if arm.spec.get('tool') else 0.01) if tool is None else tool.get('h', TOOL_H)
    rot4 = list(comp['rotor'] if rotor is None else rotor)
    if stock:
        assert not elastic
        L = [dict(m=b['m'], c=b['c'], I=b['I']) for b in arm.catalogue[:n]] + [L[n]]
        rot4 = [0.0] * 4
    for i, b in enumerate(L[:4]):
        if pseudo_inertia_min_eig(b) <= 0:
            raise ValueError('link %d is not physically consistent at unit %.3f' % (i + 1, unit))
    g = G_FIT
    tilt = arm.base_tilt if tilt is None else tilt
    gravity = '0 0 %.6g' % -g
    if tilt is not None and (tilt[0] or tilt[1]):
        gravity = '%.6g %.6g %.6g' % (tilt[0], tilt[1], -np.sqrt(g * g - tilt[0] ** 2 - tilt[1] ** 2))
    if payload is not None:
        tool_extra += ('<body name="payload" pos="%g %g %g"><inertial pos="0 0 0" mass="%g" diaginertia="1e-6 1e-6 1e-6"/></body>'
                       % (payload[1], payload[2], payload[3], payload[0]))
    lines = ['<mujoco model="wam_%s">' % name,
             '  <compiler angle="radian" meshdir="%s" autolimits="true"/>' % meshdir,
             # elastic: implicitfast, as Euler takes the drive damper explicitly and blows up when a
             # joint's damping is high and the link inertia it sees is small (J1, J3 with J2 near 0)
             '  <option timestep="%g" integrator="%s" gravity="%s">' % (timestep, 'implicitfast' if elastic else 'Euler', gravity),
             '    <flag contact="enable"/>', '  </option>',
             '  <default><joint damping="0" armature="0" frictionloss="0"/>',
             '    <geom contype="0" conaffinity="0" group="1" rgba=".85 .85 .83 1"/></default>',
             '  <asset>']
    visuals = MESH if meshes else {}
    if meshes and n == 4:  # The wrist drive housing belongs only on the 7-DOF arm.
        visuals = {**MESH, 4: [m for m in MESH[4] if m[0] != 'forearm_link_fine']}
    for k in range(1, n + 1):
        for mesh, _, _ in visuals.get(k, ()):
            lines.append('    <mesh name="%s" file="%s.stl"/>' % (mesh, mesh))
    if meshes:
        lines.append('    <mesh name="base_link_fine" file="base_link_fine.stl"/>')
    lines.append(extra_assets)
    lines += ['  </asset>', '  <worldbody>',
              '    <light pos="0 -1 3" dir="0 0.3 -1"/>',
              '    <geom name="floor" type="plane" size="3 3 .1" rgba=".9 .9 .9 1" contype="1" conaffinity="1" group="0"/>',
              '    <body name="base" pos="%s">' % _f(base_pos),
              ('      <geom type="mesh" mesh="base_link_fine" pos="0 0 %g" rgba=".3 .3 .33 1"/>' % -BASE_BELOW) if meshes else '']
    indent = '      '
    for k in range(1, n + 1):
        i = k - 1
        Tlink = dh(arm.alpha[i], arm.a[i], arm.d[i])                     # body link<k> -> DH frame k
        body = from_spatial(*spatial(L[i]['m'], L[i]['c'], L[i]['I'], Tlink))
        if k == 1:
            lines.append(indent + '<body name="link1">')
        wf = (arm.wrist_friction if wrist_friction is None else wrist_friction) or {}
        dry_j = 0.0
        if coulomb and k in (2, 3):
            dry_j = arm.joint_w[k - 2].sum() / unit
        elif k in (5, 6) and not stock and wf.get('joint'):
            dry_j = wf['joint'][k - 5] * arm.gain[k - 1] / unit       # commanded N m at the joint -> real
        loss = ' frictionloss="%.12g" %s' % (dry_j, DRY % (2 * timestep)) if dry_j else ''
        hard = ' solreflimit="%g 1" solimplimit="0.98 0.999 0.001"' % stop if stop else ''
        lines.append(indent + '  <joint name="j%d" axis="0 0 1" range="%s"%s%s/>' % (k, _f(arm.ranges[i]), hard, loss))
        lines.append(indent + '  ' + _inertial(body))
        for mesh, pos, rpy in visuals.get(k, ()):
            lines.append(indent + '  <geom type="mesh" mesh="%s" pos="%s" quat="%s"/>' % (mesh, _f(pos), _f(_euler_quat(rpy))))
        if meshes and k == n == 4:  # One straight tube from the elbow socket to the flange.
            origin, axis = Tlink[:3, 3], Tlink[:3, 2]
            lines.append(indent + '  <geom name="forearm_end" type="cylinder" size=".0425" fromto="%s %s"/>' % (
                _f(origin + axis * FOREARM_START), _f(origin + axis * arm.toolplate)))
        nxt, pos = 'link%d' % (k + 1) if k < n else 'tool', np.array([arm.a[i], 0, arm.d[i]])
        if k == n and arm.toolplate:                                     # a 4-DOF arm's flange is past its last joint
            pos = pos + dh(arm.alpha[i], 0, 0)[:3, 2] * arm.toolplate
        lines.append(indent + '  <body name="%s" pos="%s" quat="%s">' % (nxt, _f(pos), _f(_quat_rx(arm.alpha[i]))))
        indent += '  '
    # the tool body sits at the flange (DH frame 7)
    lines.append(indent + '  ' + _inertial(L[n]))
    lines.append(indent + '  <site name="flange" size=".005"/>')
    if ft:
        lines.append(indent + '  <site name="ft" size=".004"/>')
    if tool_extra:
        lines.append(tool_extra)                                         # e.g. a cup on the tool
    lines.append(indent + '  <geom name="tool" type="cylinder" size="%g %g" pos="0 0 %g" rgba=".25 .27 .3 1" contype="1" conaffinity="1" group="0"/>'
                 % (TOOL_R, tool_h / 2, tool_h / 2))
    for k in range(n, 0, -1):
        indent = indent[:-2]
        lines.append(indent + '  </body>')
    lines.append(indent + '</body>')
    lines.append(indent + '</body>')
    if elastic:                                                          # motor rotors r1-r4, motor rad
        for mo in range(4):
            lines.append('    <body name="rotor%d" pos="%s"><joint name="r%d" axis="0 0 1"/>'
                         '<inertial pos="0 0 0" mass="1e-6" diaginertia="1e-9 1e-9 1e-9"/></body>' % (mo + 1, _f(base_pos), mo + 1))
    lines.append(extra_worldbody)
    lines.append('  </worldbody>')
    # motors as fixed tendons: motor angle = j2mp q; rotor inertia and viscous friction at the motor
    lines.append('  <tendon>')
    rot = (rot4 + list(wrist_rotor))[:n]
    visc = list(arm.motor_visc / unit if not stock else np.zeros(4)) + list(wrist_visc)[:n - 4]
    wrist_friction = arm.wrist_friction if wrist_friction is None else wrist_friction
    dry = [0.0] * n                                                      # N m at the motor, real units
    if wrist_friction and not stock and n > 4:
        visc[4:] = [v / unit for v in wrist_friction.get('viscous', (0, 0, 0))]
        dry[4:] = [c / unit for c in wrist_friction.get('coulomb', (0, 0, 0))]
    if coulomb:
        dry[:4] = list(arm.motor_w.sum(1) / unit)
    for mo in range(n):
        if elastic and mo < 4:
            terms = '<joint joint="r%d" coef="1"/>' % (mo + 1)
        else:
            terms = ''.join('<joint joint="j%d" coef="%.12g"/>' % (j + 1, arm.j2mp[mo, j]) for j in range(n) if arm.j2mp[mo, j] != 0)
        loss = ' frictionloss="%.12g" %s' % (dry[mo], DRY % (2 * timestep)) if dry[mo] else ''
        lines.append('    <fixed name="m%d" armature="%.12g" damping="%.12g"%s>%s</fixed>' % (mo + 1, rot[mo], visc[mo], loss, terms))
    if elastic:
        # a<j>: joint j as the motors see it (TM^-1 r); e<j> = a<j> - q<j>, the spring and damper
        Minv = np.linalg.inv(arm.TM)
        K = np.broadcast_to(np.asarray(stiffness, float), (4,))
        C = drive_damping(K, np.asarray(rot4, float), damping_ratio, arm.TM)
        for j in range(4):
            terms = ''.join('<joint joint="r%d" coef="%.12g"/>' % (m + 1, Minv[j, m]) for m in range(4) if Minv[j, m] != 0)
            lines.append('    <fixed name="a%d">%s</fixed>' % (j + 1, terms))
            lines.append('    <fixed name="e%d" stiffness="%.12g" damping="%.12g" springlength="0">%s<joint joint="j%d" coef="-1"/></fixed>'
                         % (j + 1, K[j], C[j], terms, j + 1))
    lines.append('  </tendon>')
    lines.append('  <actuator>')
    for k in range(1, n + 1):
        trn = 'tendon="a%d"' % k if elastic and k <= 4 else 'joint="j%d"' % k
        lines.append('    <motor name="tau%d" %s gear="%.12g"/>' % (k, trn, 1.0 / unit))
    lines.append('  </actuator>')
    if ft:
        lines.append('  <sensor><force name="ft_f" site="ft"/><torque name="ft_t" site="ft"/>'
                     '<accelerometer name="ft_a" site="ft"/></sensor>')
    lines.append('</mujoco>')
    return '\n'.join(lines)
