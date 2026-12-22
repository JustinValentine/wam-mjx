"""Everything known about one arm, read from its folder arms/<name>/ (see
arms/README.md): libbarrett's configuration (kinematics, catalogue inertias,
gains, gravity calibration, motor ratios), the tool beyond the wrist, the
dynamics fit (ident/: physically consistent links 1-4, friction elements,
motor viscous, rotors, offsets) and arm.json, which holds what the fit does
not: the torque unit, per-joint torque gains, corrections, wrist rotors and
the drive stiffness.

All torques of the fit are in the arm's COMMANDED units (what libbarrett sends),
which are not newtons: on the arm the model was built for, a known mass reads
about 0.8 of its weight. `unit` below is that ratio, commanded / real.
"""
import json
import os

import numpy as np

from . import libconfig

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(_HERE, 'data')                       # pip install: the arm's files are inside the package
if not os.path.isdir(ROOT):
    ROOT = os.path.normpath(os.path.join(_HERE, '..'))   # a clone
ARMS = os.environ.get('WAM_SIM_ARMS', os.path.join(ROOT, 'arms'))


def arm_dir(name):
    """The arm's folder: in WAM_SIM_ARMS if set, else among the arms that come with the simulator."""
    places = [ARMS, os.path.join(ROOT, 'arms')]
    for d in places:
        if os.path.exists(os.path.join(d, name, 'arm.json')):
            return os.path.join(d, name)
    have = sorted({n for d in places if os.path.isdir(d) for n in os.listdir(d) if os.path.exists(os.path.join(d, n, 'arm.json'))})
    raise FileNotFoundError('no arm %r. There is: %s. Make one with: wam new (arms/README.md)' % (name, ', '.join(have)))


COUNT = 2 * np.pi / 4096          # one motor encoder count, rad
T_CTRL = 0.002                    # libbarrett's control period, s

# Standard WAM joint ranges (rad); the 7-DOF wrist version.
RANGES = np.array([[-2.6, 2.6], [-2.0, 2.0], [-2.8, 2.8], [-0.9, 3.1],
                   [-4.76, 1.24], [-1.57, 1.57], [-2.95, 2.95]])


def _read_kv(path):
    out = {}
    for line in open(path):
        line = line.split('#')[0].strip()
        if '=' in line:
            k, v = line.split('=', 1)
            out[k.strip()] = float(v)
    return out


class Arm:
    def __init__(self, name='slax', now=False):
        """now: take the controller (gains, limits, gravity calibration) from arm.json's
        "config_now", the arm's configuration today, where it has one. The model does not change."""
        self.name = name
        self.dir = arm_dir(name)
        spec = json.load(open(os.path.join(self.dir, 'arm.json')))
        self.spec = spec
        cfg = libconfig.read(os.path.join(self.dir, spec['config']))[spec['group']]
        self.cfg = cfg
        mov = cfg['kinematics']['moving']
        self.dof = len(mov)
        self.alpha = np.array([float(l['alpha_pi']) * np.pi for l in mov])
        self.a = np.array([float(l['a']) for l in mov])
        self.d = np.array([float(l['d']) for l in mov])
        self.j2mp = np.array(cfg['low_level']['j2mp'], dtype=float)        # motor angle = j2mp q
        self.TM = self.j2mp[:4, :4]

        # catalogue inertias (libbarrett, "inertial specifications Sept 2008"), DH link frames, real units
        self.catalogue = []
        for l in cfg['dynamics']['moving']:
            self.catalogue.append(dict(m=float(l['mass']), c=np.array(l['com'], float), I=np.array(l['I'], float)))

        if now and spec.get('config_now'):
            cfg = libconfig.read(os.path.join(self.dir, spec['config_now']))[spec['group']]
        jp = cfg['joint_position_control']
        self.kp = np.array(jp['kp'], float)
        self.kd = np.array(jp['kd'], float)
        self.ki = np.array(jp['ki'], float)
        self.u_limit = np.array(jp['control_signal_limit'], float)
        vf = cfg.get('joint_velocity_filter', {})
        self.omega_v = np.array(vf.get('omega_p', [180.0] * self.dof), float)
        self.gravity = libconfig.Gravity(cfg)                              # what the controller compensates

        self.unit = float(spec.get('torque_unit', 1.0))                        # commanded / real torque
        self.ranges = RANGES[:self.dof]
        tp = cfg['kinematics'].get('toolplate', {})                           # the flange, seen from the last DH frame
        self.toolplate = float(tp.get('d', 0.0))
        self.motor_slip = np.array([7.7e-3, 1.6e-2, 3.2e-2, 6.4e-2, 0.13, 0.26])   # motor rad (cable_ident.model)
        self.joint_slip = self.motor_slip / 28.25                                  # J2/J3 rad
        self.lender = Arm(spec['borrow']) if spec.get('borrow') else None     # stands in for what is not measured here
        if spec.get('fit'):
            fit = json.load(open(os.path.join(self.dir, spec['fit'])))
            self.fit = fit
            th = dict(zip(fit['labels'], fit['theta']))
            self.delta = np.array(fit['delta'], float)                     # 4 x [Lxx Lxy Lxz Lyy Lyz Lzz lx ly lz m]
            km, kj = 6, 6
            self.motor_w = np.array([[th['ms_m%d_%d' % (m + 1, i)] for i in range(km)] for m in range(4)])
            self.joint_w = np.array([[th['ms_j%d_%d' % (j, i)] for i in range(kj)] for j in (2, 3)])
            self.motor_visc = np.array([th['fv_m%d' % (m + 1)] for m in range(4)])
            self.rotor = np.array([th['Ia_m%d' % (m + 1)] for m in range(4)])
            self.offset = np.array([th['off_j%d' % (j + 1)] for j in range(4)])
        else:                                                              # not calibrated: catalogue links
            self.fit = self.delta = None
            o, k = self.lender, self.unit / self.lender.unit if self.lender else 0.0
            self.motor_w = o.motor_w * k if o else np.zeros((4, 6))
            self.joint_w = o.joint_w * k if o else np.zeros((2, 6))
            self.motor_visc = o.motor_visc * k if o else np.zeros(4)
            self.rotor = np.full(4, float(spec.get('motor_rotor', 9.29e-5))) * self.unit
            self.offset = np.zeros(4)

        t = _read_kv(os.path.join(self.dir, spec['tool'])) if spec.get('tool') else dict(mass=1e-6, com_x=0.0, com_y=0.0, com_z=0.0)
        self.tool = dict(m=t['mass'], c=np.array([t['com_x'], t['com_y'], t['com_z']]))

        # arm.json: what the fit does not give
        self.gain = np.array(spec.get('joint_gain', [1.0] * self.dof), float)  # delivered torque per joint / unit
        self.offset_add = np.array(spec.get('offset_add', [0.0] * 4), float)    # N m added to the fit's offsets
        self.cogging_scale = float(spec.get('cogging_scale', 0.0))
        self.cogging_file = os.path.join(self.dir, spec['cogging']) if spec.get('cogging') else None
        self.motor_rotor = float(spec.get('motor_rotor', 9.29e-5))              # J1-J4 motors, kg m^2 (elastic drive)
        self.wrist_rotor = tuple(float(x) for x in spec.get('wrist_rotor', (1e-5, 1e-5, 1e-5)))
        self.stiffness = tuple(float(x) for x in spec.get('stiffness', (4000.0,) * 4))
        d = spec.get('damping_ratio', 0.1)                                      # one number, or one per joint J1-J4
        self.damping_ratio = float(d) if np.isscalar(d) else np.array(d, float)
        self.wrist_friction = spec.get('wrist_friction')    # dict(coulomb, viscous): motors 5-7, commanded units at the motor
        self.drive = json.load(open(os.path.join(self.dir, spec['drive']))) if spec.get('drive') else None  # Sim(drive='fitted')
        if self.drive is None and self.lender and self.lender.drive:
            # a borrowed drive: what this arm's own experiments gave replaces it, value by value
            own = {k: spec[k] for k in ('stiffness', 'damping_ratio', 'wrist_friction', 'motor_rotor', 'offset_add') if k in spec}
            if spec.get('fit'):                            # the lender's level and slip are changes since its own fit
                own.update(friction_level=[1.0] * 4, friction_slip=1.0)
            self.drive = dict(self.lender.drive, **dict(dict(offset_add=[0.0] * 4), **own))
            self.stiffness = tuple(float(x) for x in self.drive['stiffness'])        # Sim(elastic=True) has the same springs
            self.damping_ratio = np.array(self.drive['damping_ratio'], float)
        self.own_ranges = spec.get('ranges', {})                                # randomization ranges that replace the usual ones
        self.base_tilt = tuple(spec['base_tilt']) if spec.get('base_tilt') else None  # gravity's horizontal part, m/s^2

    # links 1-4 of the fit as mass, centre of mass and inertia about it (DH frame of the link, commanded units)
    def fitted_link(self, i):
        Lxx, Lxy, Lxz, Lyy, Lyz, Lzz, lx, ly, lz, m = self.delta[10 * i:10 * i + 10]
        L = np.array([[Lxx, Lxy, Lxz], [Lxy, Lyy, Lyz], [Lxz, Lyz, Lzz]])
        c = np.array([lx, ly, lz]) / m
        Ic = L - m * (c @ c * np.eye(3) - np.outer(c, c))
        return dict(m=m, c=c, I=Ic)


def dh(alpha, a, d, theta=0.0):
    """Standard DH, libbarrett's convention: Rz(theta) Tz(d) Tx(a) Rx(alpha)."""
    ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
    return np.array([[ct, -st * ca, st * sa, a * ct],
                     [st, ct * ca, -ct * sa, a * st],
                     [0, sa, ca, d],
                     [0, 0, 0, 1.0]])


def spatial(m, c, Ic, T):
    """A body (mass, com, inertia about com, in frame b) seen from frame a, T = a<-b:
    (m, first moment m c_a, L about a's origin)."""
    R, p = T[:3, :3], T[:3, 3]
    ca = p + R @ c
    I = R @ Ic @ R.T
    return m, m * ca, I + m * (ca @ ca * np.eye(3) - np.outer(ca, ca))


def from_spatial(m, h, L):
    c = h / m
    return dict(m=m, c=c, I=L - m * (c @ c * np.eye(3) - np.outer(c, c)))
