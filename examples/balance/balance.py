"""Balance a pole on a passive gimbal on the WAM's tool, and swing it up, through wam_sim.

Two ways of seeing the pole: a stereo camera on two markers (sense='camera', the default),
or the wrist's force/torque sensor and its accelerometer alone (sense='force', force_swingup()).

Per 2 ms cycle the arm gets one 7-joint position reference, as on the robot. The whole
loop (camera, estimator, LQR, IK, feedforward, the arm) is one jitted jax.lax.scan,
vmapped over randomised arms.

  camera     200 fps stereo: two markers on the pole, noise per marker (more in depth),
             frames dropped at random, delivered latency_ms later (integer ms)
  estimator  a Kalman filter on [tilt, tilt rate] in two horizontal axes, run in the past
             at the frame times and predicted to now through the commanded pivot
             accelerations (delayed by arm_lag_ms, the arm's tracking lag)
  LQR        per axis, state [tilt, rate, pivot offset, velocity, acceleration], input jerk
             (so the pivot reference has a continuous acceleration); the offset term keeps
             the hand near home
             (s_snap, band_limited(): the jerk a state too, so the command rolls off faster
             above the loop's bandwidth)
  guard      the hand may approach the workspace edges only as fast as it can stop there
  arm        pivot reference -> IK on J1, J2, J4, J6 with the pole axis (tool y) vertical
             -> joint reference, shaped so that libbarrett's PID outputs the nominal
             inverse-dynamics torque (the pole as a point mass at the pivot) on the path

After a fall (tilt beyond fail_tilt) the hand is brought back to home by the same LQR
without the pole states and the run is scored as failed at that time.
"""
import copy
import math
import os
import sys
import dataclasses
from dataclasses import dataclass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '..', '..')))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

jax.config.update('jax_enable_x64', True)

import mujoco  # noqa: E402
from mujoco import mjx  # noqa: E402
from scipy.linalg import expm, solve_discrete_are  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from wam_sim import controller  # noqa: E402
from wam_sim.sim import Sim  # noqa: E402

import kin  # noqa: E402
import model  # noqa: E402

G = 9.81
T = 0.002
# the follower's force sensor at rest (ftcal recordings of 11, 12 Nov and 6 Dec 2026, tool axes): noise density
# N/sqrt(Hz), coloured (AR(1), lag-1 correlation about 0.5); a reading every cycle in steps of 1/256 N
FT_DENS = np.array([0.0055, 0.007, 0.012])
FT_AR = 0.5
MS = 0.001
NBUF = 192                      # ms of camera and input history kept
# pivot 0.65 m out, 0.35 m above the shoulder with the gripper's mount (pivot 0.17 m from the wrist's flange);
# a shorter mount homes that much nearer, in the same arm pose, so the reach limits hold for it
HOME_PIVOT = np.array([0.65 - (0.17 - model.PIVOT_Z), 0.0, 1.35])
HOME_GUESS = np.array([0.0, 0.23, 2.10, -0.76])


@dataclass
class Config:
    # camera (world-fixed stereo pair looking at the pole from cam_az)
    latency_ms: int = 15
    frame_ms: int = 5
    noise: float = 0.0015           # per marker across the view, m (1 sigma)
    noise_depth: float = 0.005      # per marker along the view
    drop: float = 0.05
    cam_az: float = -45.0           # deg, camera position about the pole (0 = in front, +x)
    # sense='force': no camera. The pole's direction is read from the wrist's force sensor and the encoders: a pole
    # with its weight at the top is a two-force member, so the force the bearing passes points along it. What the
    # sensor carries besides the pole (mount, bearings: m_rig) and the part of the pole's own force that is not
    # along it, m (1 - l_c/l_e) (a + g), are taken out with the hand's acceleration: ft_acc='imu' reads it from the
    # accelerometer inside the sensor (it reads a + g in the sensor's own axes, so no orientation is needed for
    # it), 'cmd' takes the commanded one. The sensor is tared while the pole is held at rest (hold_s). The sign
    # (push or pull) is the one that agrees with the filter's prediction. A sample every cycle, used latency_ms
    # late (set it to 2-4).
    sense: str = 'camera'
    ft_noise: float = 1.0           # x the measured sensor noise (FT_DENS)
    ft_drift: float = 0.004         # N/s, random direction, uniform 0..this per arm
    ft_scale: float = 0.01          # scale error per axis, uniform +-this (ft_fixed: all axes 1 + this)
    ft_rot_deg: float = 1.0         # rotation error, uniform 0..this about a random axis (ft_fixed: this)
    ft_fixed: bool = False
    ft_min: float = 0.3             # of the pole's weight: with less force than this along the pole the sample is not used
    ft_r: float = 3.0               # the filter's measurement variance, x the noise of one sample at the pole's weight
    ft_ki: float = 0.5              # 1/s: while balancing, a lasting offset of the hand from where it should be is taken as
                                    # a lasting error of the measured direction (sensor drift, a tilted sensor: the tilt
                                    # the LQR holds that offset against) and taken out of it at this rate
    ft_rel: float = 0.03            # the swing filter's allowance for the force model's error, as a part of the force
    ft_acc: str = 'imu'
    acc_noise: float = 0.3          # m/s^2 rms per reading (follower recording of 23 Nov 2026: 0.20-0.34), white
    acc_scale: float = 0.02         # scale error, uniform +-this (after its calibration)
    acc_bias: float = 0.1           # m/s^2 per axis, uniform +-this
    acc_rot_deg: float = 1.0        # its axes against the force sensor's, uniform 0..this
    # estimator
    arm_lag_ms: int = 4
    proc: float = 0.1               # white angular-acceleration noise density, (rad/s^2)^2 s
    # controller (Bryson-style scales: the size of each that costs one unit)
    s_tilt: float = 0.02
    s_rate: float = 0.1
    s_pos: float = 0.05
    s_vel: float = 0.25
    s_acc: float = 4.0
    s_jerk: float = 15.0
    s_snap: float = 0.0             # m/s^4. 0: the LQR's input is the jerk, and its command falls off with frequency
                                    # only as 1/f above the loop's bandwidth. Above 0 the jerk is a state too and the
                                    # input is its rate at this cost: the command falls off as 1/f^2 above about
                                    # s_snap / s_jerk rad/s, so the loop asks little of the arm where its model is poor
                                    # (band_limited())
    a_max: float = 12.0             # pivot reference acceleration clamp, m/s^2
    j_max: float = 600.0
    reach_out: float = 0.27         # workspace about home, m: radially out (J4 1.16 there; straight at about +0.4)
    reach_in: float = 0.25          # radially in (J4 2.62 there, limit 3.1)
    reach_side: float = 0.45        # sideways (J1), as an arc at the home radius
    a_brake: float = 5.0            # the guard lets the hand move outward only as fast as it can stop by the edge
    k_guard: float = 20.0           # 1/s
    le_scale: float = 1.0           # the controller's l_e / the true one (model error)
    feedforward: bool = True
    ff_pole: str = 'free'           # inverse dynamics: 'point' (the pole as a point mass at the pivot) or 'free' (the force a free pole passes)
    inject: tuple = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)   # extra joint damping through the reference, commanded N m s/rad
    # pivot friction (randomised per arm unless fixed_pivot)
    friction: float = model.FRICTION
    damping: float = model.DAMPING
    fixed_pivot: bool = False
    # run
    tilt0: float = 0.02             # initial tilt, rad (random direction)
    hold_s: float = 0.3             # the pole is held still this long, then let go
    hold_free: bool = False         # nobody holds the pole in the hold: it hangs from its start angle and swings
                                    # freely while the arm waits (the force sensor's tare then sees a real pole; over
                                    # a whole period of the pole the swing averages out of it)
    fail_tilt: float = 0.5          # rad from vertical: fallen
    pole_len: float = model.TUBE_LEN  # tube length, m (markers at 0.4 of it and at the top)
    pole_top: float = model.TOP_M     # top weight, kg
    pole_tube: float = model.TUBE_M   # tube, kg per metre
    pole_marker: float = model.MARKER_M   # each marker, kg (0: none)
    # a path for the balanced pole (empty: stay at home). Rows (t0, cx, cy, R, wx, wy, phase): from t0 s
    # after the release the target is (cx + R cos(wx t'), cy + R sin(wy t' + phase)), t' = t - t0, m about
    # home in the world's x, y. It is the path of the pole's centre of oscillation (l_e up the pole),
    # smoothed by six lags of tau_ref; the hand's path and the lean follow from it exactly (track()).
    program: tuple = ()
    tau_ref: float = 0.12
    # swing-up (needs the gimbal's sideways axis free: model.build(free_axis=True), set by either flag)
    swing_up: bool = False          # start with the pole hanging hang0 off straight down, and swing it up
    recover: bool = False           # when the pole falls, swing it back up instead of giving up
    hang0: float = 0.15             # rad from hanging at the release
    # (tuned on a two-axis model with the yawing gimbal, the polar guard and 5-20 ms delay: 16 of 16 starts
    # caught within 8.8 s at the controller's own l_e; misses only with the pole 4-10 % shorter than assumed)
    dE_pass: float = 0.1            # energy the pump adds per bottom pass (per m g l_c; 2 from hanging to upright)
    T_pass: float = 0.3             # s, the pass's length assumed for that
    k_pump: float = 4.0             # m/s^2 per unit of u'_t: the pump's gain cap
    a_swing: float = 6.0            # m/s^2, the pump's cap
    v_side: float = 0.8             # m/s, the hand's sideways speed cap while swinging (the gimbal's yaw rate)
    k_energy: float = 5.0           # 1/(energy unit): the pump's gain toward e_ref (saturating)
    e_ref: float = 0.03             # energy aimed at (0 = just reaching upright at rest)
    kp_sw: float = 0.5              # 1/s^2, the hand's sideways centring while swinging
    kd_sw: float = 0.5              # 1/s
    kp_tilt: float = 36.0           # 1/s^2: above horizontal the stopped axis is held by radial hand motion
    kd_tilt: float = 10.0           # 1/s
    kd_low: float = 1.0             # 1/s: below horizontal it is only damped
    kp_r: float = 3.0               # 1/s^2, the hand's radial centring while swinging
    kd_r: float = 3.6               # 1/s
    tau_sw: float = 0.03            # s, the hand acceleration's lag behind the swing law's command
    catch_angle: float = 0.15       # rad: hand over to the LQR inside this (wider needs more sideways room than 0.2 m)
    catch_rate: float = 1.0         # rad/s
    recover_tilt: float = 0.6       # rad: beyond this the LQR has lost it, swing up again
    t_return: float = 4.0           # s: after a catch the path starts where the hand was and eases home over this
    routine_clock: bool = False     # the path and the pushes run on a clock that only moves while the pole is
    t_settle: float = 2.0           # balanced and this long after a catch (so a swing-up of any length fits)
    catch_v: float = 0.15           # m/s: hand over only with the hand this slow (the LQR's first move to stop a
    catch_x: float = 0.12           # m     moving hand carries it further), and this near home radially
    catch_y: float = 0.06           # m: and this near the middle sideways (the LQR may step about 0.25 m to get
                                    # under the pole, toward either side)
    fixed_yaw: bool = False         # J5 and J7 hold the tool's yaw fixed in the world (always on with the swing-up;
                                    # the wrist's limits then allow about +-0.3 m sideways: reach_side_fy)
    reach_side_fy: float = 0.30
    # the swing-up gains with fixed yaw (two-axis model, exact without yaw, sideways reach 0.2 m: 10 of 10
    # starts caught in 7-11 s, the stopped axis within 0.04 rad; 33 of 36 neighbouring settings also 10 of 10)
    k_pump_fy: float = 2.0
    a_swing_fy: float = 8.0
    kp_sw_fy: float = 1.0
    kd_sw_fy: float = 4.5
    kp_tilt_fy: float = 16.0
    kd_tilt_fy: float = 6.0
    kp_r_fy: float = 1.0            # 0.5 let the hand drift radially to the edge after a knock-down
    kd_r_fy: float = 3.0
    catch_pred: bool = False        # hand over to the LQR when its own predicted catch (the closed loop on the linear
                                    # model, from the state now, about the hand where it is) keeps the hand inside the
                                    # reach less catch_margin and the tilt under catch_tilt, in place of the fixed
                                    # window above: a pole stopped 12 deg short, or passing the top slowly with the
                                    # hand off-centre, is then caught where the window would let it go
    catch_margin: float = 0.04      # m
    catch_tilt: float = 0.3         # rad
    dE_fine: float = 0.0            # with fixed yaw: above the energy E_fine the pump adds at most about this per bottom
    E_fine: float = -0.5            # pass (0 = off: full gain to the end, which lands up to 0.07 over, the pole then
                                    # crossing the top at up to 1.6 rad/s and whirling on if that is not caught)
    e_adapt: float = 0.0            # the energy target corrects itself: at each high point of a swing (a turn above
                                    # horizontal, or the pass over the top) the energy is nearly all height, which the
                                    # angle gives whatever the pole's assumed length, and this part of its miss of the
                                    # target is added to the target (0 = off: a pole taken 2 % too long, or friction,
                                    # then stops short of the catch every time)
    e_top: float = -0.015           # the energy wanted at the high point (-0.015: the pole stops 10 deg short of upright)
    a_kick: float = 0.0             # m/s^2: one sine of sideways hand acceleration at the release, t_kick long, to start
    t_kick: float = 0.4             # a pole that hangs at rest (the pump only amplifies a swing that is there)
    sw_damp_low: bool = False       # below horizontal the stopped axis is only damped (kd_low_fy) and the hand centred
                                    # directly (kp_r, kd_r), in place of holding the axis at zero: a lasting error of
                                    # the measured angle then moves nothing (held at zero, each degree of it parks the
                                    # hand about 0.16 m out, which a force sensor's cross-talk is enough for)
    kd_low_fy: float = 2.0          # 1/s
    lqr_out_above: float = 0.5      # cos of the pole's angle from upright: nearer the top, the LQR's out-axis
    e_ref_fy: float = -0.005          # rise to about 0.1 rad short of upright and stop there (above 0 it loops over the top;
                                      # starts caught, 6 rigid + 6 elastic: 6/6 and 4/6 at -0.005, 6/6 and 2/6 at 0.01)


def force_swingup(**kw):
    """Swing-up and balance seen by the wrist's force/torque sensor and its accelerometer alone: the
    gripper off (run with WAM_POLE_MOUNT=bare, a bearing 5 cm beyond the sensor), a 0.6 m pole with 0.5 kg
    at the top. The pole hangs freely for hold_s while the sensor is zeroed (over one swing period),
    a small kick of the hand starts the swing, the energy pump brings it up, and the LQR catches it
    once its predicted path fits inside the hand's reach. kw: other Config fields."""
    return dataclasses.replace(Config(), **dict(dict(
        pole_len=0.6, pole_top=0.5, pole_tube=0.08, pole_marker=0.0, swing_up=True, sense='force', latency_ms=2,
        drop=0.0, hang0=0.01, hold_s=3.0, hold_free=True, a_kick=2.0, sw_damp_low=True, catch_pred=True,
        catch_margin=0.07, e_ref_fy=-0.05, catch_tilt=0.4, e_adapt=0.7), **kw))


def band_limited(**kw):
    """force_swingup() with the balance law's command kept low: the LQR carries the hand's jerk as a
    state (s_snap), so above its bandwidth (2 Hz) its command falls off as 1/f^2, not 1/f. The arm's
    model is good to a few Hz and poor above; this law asks less than half as much of the arm there
    (6-9 % of the commanded hand acceleration's power above 4 Hz against 22-30 %), for about 0.2 deg
    more tilt. kw: other Config fields."""
    return force_swingup(**dict(dict(s_jerk=10.0, s_snap=200.0), **kw))


def lqr_design(cfg: Config, le, c_visc=0.0, snap=None):
    """Discrete LQR (2 ms) per axis on [tilt, rate, p, v, a], input jerk. Returns K (5,), A, B.
    snap (default cfg.s_snap) above 0: on [tilt, rate, p, v, a, jerk], input the jerk's rate; K (6,)."""
    snap = cfg.s_snap if snap is None else snap
    n = 6 if snap > 0 else 5
    Ac = np.zeros((n, n))
    Ac[0, 1] = 1
    Ac[1, 0] = G / le
    Ac[1, 1] = -c_visc
    Ac[1, 4] = -1 / le
    Ac[2, 3] = 1
    Ac[3, 4] = 1
    if n == 6:
        Ac[4, 5] = 1
    Bc = np.zeros((n, 1))
    Bc[n - 1, 0] = 1
    M = expm(np.block([[Ac, Bc], [np.zeros((1, n + 1))]]) * T)
    A, B = M[:n, :n], M[:n, n:]
    Q = np.diag(1 / np.array([cfg.s_tilt, cfg.s_rate, cfg.s_pos, cfg.s_vel, cfg.s_acc, cfg.s_jerk][:n]) ** 2)
    R = np.array([[1 / (snap if n == 6 else cfg.s_jerk) ** 2]])
    P = solve_discrete_are(A, B, Q, R)
    K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    return K[0], A, B


def hand_lqr(cfg: Config):
    """The hand alone (after a fall): [p, v, a] back to home, gently."""
    Ac = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0.0]])
    Bc = np.array([[0], [0], [1.0]])
    M = expm(np.block([[Ac, Bc], [np.zeros((1, 4))]]) * T)
    A, B = M[:3, :3], M[:3, 3:]
    Q = np.diag([1 / 0.05 ** 2, 1 / 0.2 ** 2, 1 / 1.0 ** 2])
    R = np.array([[1 / 20.0 ** 2]])
    P = solve_discrete_are(A, B, Q, R)
    return np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)[0]


def camera_cov(cfg: Config):
    """Marker noise covariance in the world (3, 3)."""
    a = np.radians(cfg.cam_az)
    n = -np.array([np.cos(a), np.sin(a), -0.15])           # view direction (camera a little above)
    n /= np.linalg.norm(n)
    return cfg.noise ** 2 * np.eye(3) + (cfg.noise_depth ** 2 - cfg.noise ** 2) * np.outer(n, n)


def filter_design(cfg: Config, le):
    """1 ms model for [tx, wx, ty, wy] with input pivot acceleration (ax, ay)."""
    Ac = np.array([[0, 1], [G / le, 0.0]])
    Bc = np.array([[0], [-1 / le]])
    M = expm(np.block([[Ac, Bc], [np.zeros((1, 3))]]) * MS)
    A2, B2 = M[:2, :2], M[:2, 2:]
    A = np.kron(np.eye(2), A2)
    B = np.kron(np.eye(2), B2)
    q = cfg.proc * np.array([[MS ** 3 / 3, MS ** 2 / 2], [MS ** 2 / 2, MS]])
    Q = np.kron(np.eye(2), q)
    H = np.array([[1, 0, 0, 0], [0, 0, 1, 0.0]])
    mk = model.markers(cfg.pole_len)
    s = mk[1] - mk[0]
    R = 2 * camera_cov(cfg)[:2, :2] / s ** 2
    Apow = np.stack([np.linalg.matrix_power(A, n) for n in range(NBUF + 1)])
    return dict(A=A, B=B, Q=Q, H=H, R=R, Apow=Apow, ApowB=Apow @ B)


def home_q(K=None):
    if K is not None and K.fixed_yaw:
        return K.ik_np(HOME_PIVOT, K.guess, iters=30)
    qf = kin.ik_np(HOME_PIVOT, HOME_GUESS, iters=30)
    return qf


def pole_kw(cfg):
    """The pole of a Config, as model.build's keywords."""
    return dict(length=cfg.pole_len, top=cfg.pole_top, tube=cfg.pole_tube, marker=cfg.pole_marker)


class Runner:
    """B arms (nominal or randomised) closing the loop in one jitted, vmapped scan."""

    def __init__(self, cfg: Config = None, keys=None, elastic=False, nominal_copies=1, seed=0):
        self.cfg = cfg or Config()
        cfg = self.cfg
        self.elastic = elastic
        xml = model.build(elastic=elastic, free_axis=cfg.swing_up or cfg.recover, **pole_kw(cfg))
        self.sim = Sim(xml=model.with_ft(xml) if cfg.sense == 'force' else xml)
        m = self.sim.model
        self.pq = jnp.asarray([int(m.joint(n).qposadr[0]) for n in ('gx', 'gy')])
        self.pd = jnp.asarray([int(m.joint(n).dofadr[0]) for n in ('gx', 'gy')])
        self.pole = m.body('pole').id
        self.sites = jnp.asarray([m.site('marker0').id, m.site('marker1').id, m.site('pivot').id])
        p = self.sim.params()
        if keys is None:
            self.params = jax.tree_util.tree_map(lambda x: jnp.stack([x] * nominal_copies), p)
            B = nominal_copies
            fr = np.full(B, cfg.friction)
            dm = np.full(B, cfg.damping)
        else:
            self.params = jax.vmap(lambda k: self.sim.randomize(k, p))(keys)
            B = len(keys)
            rng = np.random.default_rng(seed + 777)
            if cfg.fixed_pivot:
                fr, dm = np.full(B, cfg.friction), np.full(B, cfg.damping)
            else:
                fr = np.exp(rng.uniform(*np.log(model.FRICTION_RANGE), B))
                dm = rng.uniform(*model.DAMPING_RANGE, B)
        self.B = B
        self.fric = jnp.asarray(fr)
        self.damp = jnp.asarray(dm)
        # nominal inverse dynamics: rigid arm, mount, the pole as a point mass at the pivot
        self.idm = mujoco.MjModel.from_xml_string(model.build(pivot=False, **pole_kw(cfg)))
        self.idmx = mjx.put_model(self.idm)
        self.unit = float(p.unit)
        pp = model.pole_params(**pole_kw(cfg))
        self.pp = pp
        self.le_c = pp['le'] * cfg.le_scale
        self.K, A_, B_ = lqr_design(cfg, self.le_c)
        self.K5 = lqr_design(cfg, self.le_c, snap=0.0)[0]          # the jerk-input law (the swing-up's out-axis)
        Acl, rows = A_ - B_ @ np.atleast_2d(self.K), [np.eye(len(self.K))]
        step = np.linalg.matrix_power(Acl, 25)                   # every 50 ms for 2.5 s
        for _ in range(50):
            rows.append(rows[-1] @ step)
        self.catchM = np.stack(rows)                             # (51, n, n): the LQR's closed loop from a state
        self.Kh = hand_lqr(cfg)
        self.F = filter_design(cfg, pp['le'] * cfg.le_scale)
        if cfg.sense == 'force':
            self.m_rig = model.beyond_sensor(**pole_kw(cfg))
            sd = cfg.ft_noise * FT_DENS.max() * (1 - FT_AR) / np.sqrt(2 * T) / np.sqrt(1 - FT_AR ** 2)     # N, one sample
            if cfg.ft_acc == 'imu':
                sd = np.hypot(sd, (self.m_rig + pp['m'] * (1 - pp['lc'] / pp['le'])) * cfg.acc_noise)
            self.F['R'] = cfg.ft_r * (sd / (pp['m'] * G)) ** 2 * np.eye(2)
            self.sdF = max(np.sqrt(cfg.ft_r) * np.hypot(sd, pp['m'] * cfg.acc_noise if cfg.ft_acc == 'imu' else 0.0), 0.05)
            rng = np.random.default_rng(seed + 999)
            if cfg.ft_fixed:
                scale, ang = np.full((B, 3), 1 + cfg.ft_scale), np.full(B, np.radians(cfg.ft_rot_deg))
            else:
                scale, ang = 1 + rng.uniform(-cfg.ft_scale, cfg.ft_scale, (B, 3)), rng.uniform(0, np.radians(cfg.ft_rot_deg), B)
            ax = rng.normal(size=(B, 3))
            ax /= np.linalg.norm(ax, axis=1, keepdims=True)
            df = rng.normal(size=(B, 3))
            df /= np.linalg.norm(df, axis=1, keepdims=True)
            axa = rng.normal(size=(B, 3))
            axa /= np.linalg.norm(axa, axis=1, keepdims=True)
            anga = rng.uniform(0, np.radians(cfg.acc_rot_deg), B)
            self.se = dict(se_scale=jnp.asarray(scale), se_rot=jnp.asarray(Rotation.from_rotvec(ax * ang[:, None]).as_matrix()),
                           se_drift=jnp.asarray(df * rng.uniform(0, cfg.ft_drift, (B, 1))),
                           sa_scale=jnp.asarray(1 + rng.uniform(-cfg.acc_scale, cfg.acc_scale, B)),
                           sa_bias=jnp.asarray(rng.uniform(-cfg.acc_bias, cfg.acc_bias, (B, 3))),
                           sa_rot=jnp.asarray(Rotation.from_rotvec(axa * anga[:, None]).as_matrix()))
        self.cov = camera_cov(cfg)
        self.fy = cfg.fixed_yaw or cfg.swing_up or cfg.recover
        self.kin = kin.Kin(self.fy)
        self.home_qf = home_q(self.kin)
        self.home = np.asarray(self.kin.task(jnp.asarray(self.home_qf)))[:3]
        self._build()

    # ------------------------------------------------------------------ jax
    def _build(self):
        cfg, sim = self.cfg, self.sim
        F = {k: jnp.asarray(v) for k, v in self.F.items()}
        K, Kh, K5 = jnp.asarray(self.K), jnp.asarray(self.Kh), jnp.asarray(self.K5)
        snap = len(self.K) == 6
        catchM = jnp.asarray(self.catchM)
        Lc = jnp.asarray(np.linalg.cholesky(self.cov))
        home = jnp.asarray(self.home)
        idmx = self.idmx
        unit = jnp.asarray(self.unit / self.sim.arm.gain)   # per joint: J6 delivers more per commanded N m
        pq, pd, pole, sites = self.pq, self.pd, self.pole, self.sites
        inj = jnp.asarray(cfg.inject, float)
        mp, lcle, lc_p = self.pp['m'], self.pp['lc'] / self.pp['le'], self.pp['lc']
        jac_pivot = jax.jacfwd(lambda q: kin.pivot(q)[0])
        force = cfg.sense == 'force'
        if force:
            m_eff = float(self.m_rig + mp * (1 - lcle))       # what moves with the hand, and the pole's force across itself
            sdF = float(self.sdF)
            m_rig = float(self.m_rig)
            sig_f = jnp.asarray(cfg.ft_noise * FT_DENS * (1 - FT_AR) / np.sqrt(2 * T))        # AR(1) innovation, N
            ZH = jnp.array([0.0, 0.0, 1.0])
        D, L, FR = int(cfg.latency_ms), int(cfg.arm_lag_ms), int(cfg.frame_ms)
        assert D + L + 4 < NBUF
        hold = int(round(cfg.hold_s / T))
        r_top = model.markers(cfg.pole_len)[1]
        I4 = jnp.eye(4)
        prog = jnp.asarray(np.array(cfg.program, float).reshape(-1, 7)) if len(cfg.program) else None
        le_c = float(self.le_c)
        tau_r = float(cfg.tau_ref)
        # y^(n) tau^n = sum_k C(n, k) (-1)^(n-k) x_(6-k): the derivatives of the last lag's output
        BIN = jnp.asarray([[(-1.0) ** (n - k) * math.comb(n, k) if k <= n else 0.0 for k in range(6)] for n in range(6)])

        def track(yf):
            """The pendulum's own trajectory for a path y of its centre of oscillation (flat output:
            y = p + l_e tilt, so tilt = y'' / g and p = y - l_e y'' / g). yf (6, 2): the lag chain,
            raw target first. Returns the LQR's reference (2 axes, [tilt, rate, p, v, a]) and jerk (2,)."""
            d = (BIN @ yf[::-1]) / (tau_r ** jnp.arange(6.0))[:, None]          # (6 derivatives, 2 axes)
            zr = jnp.stack([d[2] / G, d[3] / G, d[0] - le_c * d[2] / G, d[1] - le_c * d[3] / G, d[2] - le_c * d[4] / G], 1)
            return zr, d[3] - le_c * d[5] / G

        def path_target(tk):
            if prog is None:
                return jnp.zeros(2)
            i = jnp.clip(jnp.sum(tk >= prog[:, 0]) - 1, 0, prog.shape[0] - 1)
            t0, cx, cy, R, wx, wy, ph = prog[i]
            on = tk >= prog[0, 0]
            return on * jnp.stack([cx + R * jnp.cos(wx * (tk - t0)), cy + R * jnp.sin(wy * (tk - t0) + ph)])

        def tilt(d):
            z = d.xmat[pole][:, 2]
            return jnp.array([jnp.arctan2(z[0], z[2]), jnp.arctan2(z[1], z[2])]), jnp.arccos(jnp.clip(z[2], -1, 1))

        r0 = float(np.linalg.norm(self.home[:2]))
        r_lo, r_hi, phi_hi = r0 - cfg.reach_in, r0 + cfg.reach_out, (cfg.reach_side_fy if self.fy else cfg.reach_side) / r0
        K_ = self.kin
        fy = self.fy

        def polar(pxy, vxy):
            c = home[:2] + pxy
            r = jnp.linalg.norm(c)
            er = c / r
            et = jnp.array([-er[1], er[0]])
            return r, jnp.arctan2(c[1], c[0]), er, et

        def edge(d_lo, d_hi, v, a):
            """1-D guard: distances to the low and high edges, velocity and acceleration along +."""
            a = jnp.minimum(a, cfg.k_guard * (jnp.sqrt(2 * cfg.a_brake * jnp.maximum(d_hi, 0.0)) - v))
            return jnp.maximum(a, cfg.k_guard * (-jnp.sqrt(2 * cfg.a_brake * jnp.maximum(d_lo, 0.0)) - v))

        def guard(pxy, vxy, a):
            r, phi, er, et = polar(pxy, vxy)
            ar = edge(r - r_lo, r_hi - r, vxy @ er, a @ er)
            at = edge(r * (phi + phi_hi), r * (phi_hi - phi), vxy @ et, a @ et)
            out = ar * er + at * et
            return jnp.clip(out, -cfg.a_max, cfg.a_max)

        def clamp(pxy, vxy):
            """Last resort: project onto the workspace (slightly larger than the guard's) and drop the
            outward velocity."""
            r, phi, er, et = polar(pxy, vxy)
            m = 0.02
            rc = jnp.clip(r, r_lo - m, r_hi + m)
            pc = jnp.clip(phi, -phi_hi - m / r0, phi_hi + m / r0)
            c = rc * jnp.array([jnp.cos(pc), jnp.sin(pc)])
            vr, vt = vxy @ er, vxy @ et
            vr = jnp.where((rc != r) & (vr * (r - rc) > 0), 0.0, vr)
            vt = jnp.where((pc != phi) & (vt * (phi - pc) > 0), 0.0, vt)
            return c - home[:2], vr * er + vt * et

        # -- the swing-up's estimator: an EKF on [tx, wx, ty, wy] valid at any angle, in the hand's frame
        # (x radial out from J1, y sideways): ty is about the free axis (+-pi hanging), tx the tilt the
        # gimbal's stops limit; tx = atan2(ux, |(uy, uz)|), ty = atan2(uy, uz) for the pole's direction u
        swing = cfg.swing_up or cfg.recover

        def wrap(a):
            return jnp.arctan2(jnp.sin(a), jnp.cos(a))

        def u_of(th):
            """The pole's unit direction in the hand's frame (out, side, up) from [tx, ty]."""
            return jnp.stack([jnp.sin(th[0]), jnp.cos(th[0]) * jnp.sin(th[1]), jnp.cos(th[0]) * jnp.cos(th[1])])

        def zx(v):
            return jnp.stack([-v[1], v[0], 0.0 * v[2]])                         # z x v

        def accel(x, u, Om=0.0, Omd=0.0):
            """Angular accelerations [tx'', ty''] for hand acceleration u (2, hand frame), the frame yawing
            with J1 at Om (rad/s, Omd its rate). The pole is a spherical pendulum (a slender pole: the
            gimbal's hold on its spin costs nothing): u'' = (g - a)_perp / l_e in the world, seen here
            from the turning frame."""
            th, om = jnp.stack([x[0], x[2]]), jnp.stack([x[1], x[3]])
            uu = u_of(th)
            J = jax.jacfwd(u_of)(th)
            Jdq = jax.jvp(lambda t: jax.jacfwd(u_of)(t) @ om, (th,), (om,))[1]
            phys = (jnp.array([0.0, 0.0, -G]) - jnp.concatenate([u, jnp.zeros(1)])) / le_c
            rhs = phys - Jdq - Omd * zx(uu) - 2 * Om * zx(J @ om) - Om ** 2 * zx(zx(uu))
            return jnp.linalg.solve(J.T @ J, J.T @ rhs)

        def udot_w(x, Om):
            """The pole direction's rate in the world, in hand-frame axes."""
            th, om = jnp.stack([x[0], x[2]]), jnp.stack([x[1], x[3]])
            return jax.jacfwd(u_of)(th) @ om + Om * zx(u_of(th))

        def yaw(ref):
            """J1's rate and acceleration for the hand reference ref (2, 3) (the tool yaws with J1)."""
            cc, v, a = home[:2] + ref[:, 0], ref[:, 1], ref[:, 2]
            r2 = cc @ cc
            Om = (cc[0] * v[1] - cc[1] * v[0]) / r2
            return Om, (cc[0] * a[1] - cc[1] * a[0]) / r2 - 2 * Om * (cc @ v) / r2

        def ek_f(x, u, Om=0.0, Omd=0.0):
            al = accel(x, u, Om, Omd)
            w = jnp.stack([x[1], x[3]]) + MS * al
            return jnp.stack([x[0] + MS * w[0], w[0], x[2] + MS * w[1], w[1]])

        ek_jac = jax.jacfwd(ek_f)

        def ekf_step(x, P, u, z, valid, Om, Omd):
            A = ek_jac(x, u, Om, Omd)
            x = ek_f(x, u, Om, Omd)
            P = A @ P @ A.T + F['Q']
            S = F['H'] @ P @ F['H'].T + F['R']
            Kk = P @ F['H'].T @ jnp.linalg.inv(S)
            nu = wrap(z - F['H'] @ x)
            xu = x + Kk @ nu
            Pu = (I4 - Kk @ F['H']) @ P
            return jnp.where(valid, xu, x), jnp.where(valid, Pu, P)

        def h_force(x, w):
            """The pivot's force along the pole (3, N) for the pole state x, the pivot accelerating at w - g z:
            what is left of the pivot force m (w + l_c u'') once m (1 - l_c/l_e) w is taken off."""
            uu = u_of(jnp.stack([x[0], x[2]]))
            ud = udot_w(x, 0.0)
            return mp * lc_p * ((w @ uu) / le_c - ud @ ud) * uu

        h_jac = jax.jacfwd(h_force)

        def ekf_step_f(x, P, u, zf, valid):
            """The swing filter's step on the force itself (zf: [force along the pole (3), w (3)], world axes;
            no yaw). Unlike the force's direction it stays a measurement where the force passes through
            zero (a pole that just reaches upright pushes on the pivot only inside about 48 deg of it)."""
            A = ek_jac(x, u, 0.0, 0.0)
            x = ek_f(x, u, 0.0, 0.0)
            P = A @ P @ A.T + F['Q']
            z, w = zf[:3], zf[3:6]
            Hj = h_jac(x, w)
            S = Hj @ P @ Hj.T + (sdF ** 2 + (cfg.ft_rel * jnp.linalg.norm(z)) ** 2) * jnp.eye(3)
            Kk = P @ Hj.T @ jnp.linalg.inv(S)
            xu = x + Kk @ (z - h_force(x, w))
            Pu = (I4 - Kk @ Hj) @ P
            return jnp.where(valid, xu, x), jnp.where(valid, Pu, P)

        def pole_force(x, a, Om):
            """Force the pole needs from the pivot beyond a point mass's (hand frame, 3): m l_c u'' (world)."""
            uu = u_of(jnp.stack([x[0], x[2]]))
            ud = udot_w(x, Om)
            g_a = jnp.array([0.0, 0.0, -G]) - jnp.concatenate([a, jnp.zeros(1)])
            return mp * lc_p * ((g_a - uu * (uu @ g_a)) / le_c - (ud @ ud) * uu)

        def kf_step(x, P, u, z, valid):
            x = F['A'] @ x + F['B'] @ u
            P = F['A'] @ P @ F['A'].T + F['Q']
            S = F['H'] @ P @ F['H'].T + F['R']
            Kk = P @ F['H'].T @ jnp.linalg.inv(S)
            xu = x + Kk @ (z - F['H'] @ x)
            Pu = (I4 - Kk @ F['H']) @ P
            return jnp.where(valid, xu, x), jnp.where(valid, Pu, P)

        def make_f(p, fr, dm, pushes, c0):
            """One control cycle f(c, k, a=None, residual=True) for one arm; a (2,) is added to the LQR's
            jerk (residual=True) or replaces it (RL)."""
            simv = copy.copy(sim)
            simv.mx = sim.mx.replace(dof_frictionloss=sim.mx.dof_frictionloss.at[pd].set(fr),
                                     dof_damping=sim.mx.dof_damping.at[pd].set(dm))
            kp, kd = p.ctrl.kp, p.ctrl.kd
            d_id0 = mjx.make_data(idmx)

            def f(c, k, a=None, residual=True):
                s = c['s']
                tk = k * T
                rt0 = c['rt']                       # the routine clock (Config.routine_clock)
                # -- estimator: the past filter from tau-2 to tau, then predicted to now
                x, P = c['x'], c['P']
                ub, zb, vb = c['ub'], c['zb'], c['vb']
                x, P = kf_step(x, P, ub[D + 1 + L], zb[D + 1], vb[D + 1])
                x, P = kf_step(x, P, ub[D + L], zb[D], vb[D])
                us = jax.lax.dynamic_slice(ub, (L, 0), (NBUF - L, 2))[:D]
                mode = c['mode']
                held = k < hold
                if swing:
                    # the hand's frame: rows er (out from J1), et (sideways); the free axis is along er
                    if fy:      # the gimbal keeps its orientation in the world: world x and y, no yaw
                        er_, et_ = jnp.array([1.0, 0.0]), jnp.array([0.0, 1.0])
                    else:
                        _, _, er_, et_ = polar(c['ref'][:, 0], c['ref'][:, 1])
                    Rl = jnp.stack([er_, et_])
                    Om, Omd = (0.0, 0.0) if fy else yaw(c['ref'])
                    xe, Pe = c['xe'], c['Pe']
                    zfb = c['zfb']
                    if force:       # one force sample a cycle, with the newer step
                        ffb = c['ffb']
                        xe, Pe = ekf_step(xe, Pe, Rl @ ub[D + 1 + L], zfb[D + 1], False, Om, Omd)
                        xe, Pe = ekf_step_f(xe, Pe, Rl @ ub[D + L], ffb[D], ffb[D, 6] > 0)
                    else:
                        xe, Pe = ekf_step(xe, Pe, Rl @ ub[D + 1 + L], zfb[D + 1], vb[D + 1], Om, Omd)
                        xe, Pe = ekf_step(xe, Pe, Rl @ ub[D + L], zfb[D], vb[D], Om, Omd)
                    enow = xe
                    for i in range(D - 1, -1, -1):
                        enow = ek_f(enow, Rl @ us[i], Om, Omd)
                    ty_w = wrap(enow[2])
                    catch = (mode == 0) & ~held & (jnp.abs(ty_w) < cfg.catch_angle) & (jnp.abs(enow[0]) < cfg.catch_angle) \
                        & (jnp.abs(enow[3]) < cfg.catch_rate) & (jnp.abs(enow[1]) < cfg.catch_rate) \
                        & (jnp.linalg.norm(c['ref'][:, 1]) < cfg.catch_v) & (jnp.abs(c['ref'][0, 0]) < cfg.catch_x) \
                        & (jnp.abs(c['ref'][1, 0]) < cfg.catch_y) \
                        & (ty_w * enow[3] < 0.02)               # approaching upright (or nearly still), not leaving it
                    fell = (mode == 1) & ~held & bool(cfg.recover) & (jnp.maximum(jnp.abs(enow[0]), jnp.abs(ty_w)) > cfg.recover_tilt)
                    if cfg.catch_pred and fy:
                        z0 = jnp.stack([jnp.stack([enow[0], ty_w]), jnp.stack([enow[1], enow[3]]), jnp.zeros(2),
                                        c['ref'][:, 1], c['ref'][:, 2]] + ([c['jb']] if snap else []), 1)   # (axis, n), about the hand
                        zt = jnp.einsum('kij,aj->aki', catchM, z0)                             # (axis, time, 5)
                        hp = c['ref'][:, 0][:, None] + zt[:, :, 2]
                        mg_ = cfg.catch_margin
                        catch = (mode == 0) & ~held & jnp.all(jnp.abs(zt[:, :, 0]) < cfg.catch_tilt) \
                            & jnp.all((hp[0] > -cfg.reach_in + mg_) & (hp[0] < cfg.reach_out - mg_)) \
                            & jnp.all(jnp.abs(hp[1]) < cfg.reach_side_fy - mg_)
                    mode = jnp.where(catch, 1, jnp.where(fell, 0, mode))
                    pc = jnp.where(catch, c['ref'][:, 0], c['pc'])
                    tc = jnp.where(catch, tk, c['tc'])
                    # while swinging, the linear filter follows the EKF (from the catch on, it runs alone)
                    thw = Rl.T @ jnp.stack([xe[0], wrap(xe[2])])
                    omw = Rl.T @ jnp.stack([xe[1], xe[3]])
                    xs = jnp.stack([thw[0], omw[0], thw[1], omw[1]])
                    x = jnp.where(mode == 0, xs, x)
                    P = jnp.where(mode == 0, jnp.diag(jnp.array([1e-4, 4e-2, 1e-4, 4e-2])), P)
                xnow = F['Apow'][D] @ x + jnp.einsum('aij,aj->i', F['ApowB'][:D], us)
                # -- LQR (pivot reference states per axis: ref (2, 3) = [p, v, a])
                ref = c['ref']
                th = jnp.stack([xnow[0::2], xnow[1::2]], 1)                     # (2 axes, [tilt, rate])
                z5 = jnp.concatenate([th, ref], 1)
                # the path: the lags move toward the target, and the LQR regulates about their trajectory
                yf = c['yf']
                zr, jr = track(yf)
                tgt = path_target(rt0 if cfg.routine_clock else tk - hold * T)
                if swing:       # after a catch: start at the hand and ease to the path (no step for the LQR)
                    w_ret = 0.5 * (1 + jnp.cos(jnp.pi * jnp.clip((tk - tc) / cfg.t_return, 0.0, 1.0)))
                    tgt = tgt + w_ret * (pc - tgt)
                yf = yf + (T / tau_r) * (jnp.concatenate([tgt[None], yf[:-1]]) - yf)
                if snap:        # the jerk is the LQR's own state jb; its rate is the input, held over the cycle
                    sn = -(jnp.concatenate([z5 - zr, (c['jb'] - jr)[:, None]], 1) @ K)
                    j_lqr = c['jb'] + 0.5 * T * sn
                else:
                    j_lqr = jr - ((z5 - zr) @ K)
                j_bal = j_lqr if a is None else (j_lqr + a if residual else a)
                j_hand = -(ref @ Kh)
                failed = c['failed']
                j = jnp.where(failed | held, j_hand, j_bal)
                if swing:
                    # energy pumping on the sideways axis (the world's energy per m g l_c: 0 upright at rest,
                    # -2 hanging; dE/dt = -u'.a / g). The pump adds about dE_pass per bottom pass, no more: the
                    # gimbal yaws with J1 (rate v_t / r), and the Coriolis kick it gives the stopped axis at a
                    # bottom pass grows with the energy added there (about g dE / r rad/s^2)
                    ud = udot_w(enow, Om)
                    E = 0.5 * le_c / G * (ud @ ud) + u_of(jnp.stack([enow[0], enow[2]]))[2] - 1.0
                    wb2 = jnp.maximum(2 * G / le_c * (E + 2), 0.25)                    # swing rate^2 at the bottom
                    k_p = cfg.k_pump_fy if fy else jnp.minimum(G * cfg.dE_pass / (wb2 * cfg.T_pass), cfg.k_pump)
                    if fy and cfg.dE_fine > 0:
                        k_p = jnp.where(E > cfg.E_fine, jnp.minimum(k_p, G * cfg.dE_fine / (wb2 * cfg.T_pass)), k_p)
                    a_cap = cfg.a_swing_fy if fy else cfg.a_swing
                    e_ref0 = cfg.e_ref_fy if fy else cfg.e_ref
                    # a high point: the swing turns above horizontal, or passes over the top
                    uzn = jnp.cos(enow[0]) * jnp.cos(enow[2])
                    # (only once the pump had finished: the energy read at the bottom before it was on target)
                    E_lo = jnp.where(uzn < -0.8, E, c['E_lo'])
                    high = (mode == 0) & ~held & (tk - c['t_adj'] > 0.5) & (jnp.abs(e_ref0 + c['e_adj'] - E_lo) < 0.08) \
                        & (((uzn > 0.3) & (enow[3] * c['wyp'] < 0)) | ((uzn > 0.9) & (ty_w * c['typ'] < 0)))
                    e_adj = jnp.where(high, jnp.clip(c['e_adj'] + cfg.e_adapt * (cfg.e_top - E), -0.15, 0.15), c['e_adj'])
                    t_adj = jnp.where(high, tk, c['t_adj'])
                    pump = jnp.clip(-k_p * jnp.clip(cfg.k_energy * (e_ref0 + e_adj - E), -1.0, 1.0) * ud[1],
                                    -a_cap, a_cap)
                    v_r, v_t = ref[:, 1] @ er_, ref[:, 1] @ et_
                    if fy:      # straight axes: out = world x, side = world y
                        rr, side, cent = r0 + ref[0, 0], ref[1, 0], 0.0
                    else:
                        rr, ph, _, _ = polar(ref[:, 0], ref[:, 1])
                        side, cent = rr * ph, v_t ** 2 / rr
                    if fy:
                        t_sw = tk - hold * T
                        kick = jnp.where(t_sw < cfg.t_kick, cfg.a_kick * jnp.sin(2 * jnp.pi * t_sw / cfg.t_kick), 0.0)
                        a_t = pump + kick - cfg.kp_sw_fy * side - cfg.kd_sw_fy * v_t
                    else:
                        a_t = pump - cfg.kp_sw * side - cfg.kd_sw * v_t
                        a_t = jnp.clip(a_t, -20.0 * (cfg.v_side + v_t), 20.0 * (cfg.v_side - v_t))   # sideways speed cap
                    # radial: on the arc r'' = a_r + v_t^2 / r; the wanted r'' is a centring spring
                    a_rd = -cfg.kp_r * (rr - r0) - cfg.kd_r * v_r - cent
                    cy = jnp.cos(enow[2])
                    # above horizontal the stopped axis is an inverted pendulum: held by the radial acceleration
                    # giving tx'' = -kp (tx - tx_ref) - kd wx (affine in it), and the hand centred through the
                    # lean tx_ref (a lean holds a radial acceleration g cos(ty) tan(tx_ref))
                    tx_ref = jnp.where(cy > 0.3, jnp.clip(jnp.arctan(a_rd / (G * jnp.maximum(cy, 0.3))), -0.25, 0.25), 0.0)
                    fx = lambda ar: accel(enow, jnp.stack([ar, a_t]), Om, Omd)[0]
                    f0, br = fx(0.0), jax.grad(fx)(0.0)
                    a_up = (-cfg.kp_tilt * (enow[0] - tx_ref) - cfg.kd_tilt * enow[1] - f0) / jnp.minimum(br, -0.3 / le_c)
                    # below it the stopped axis is a stable pendulum: damp it and centre the hand directly
                    a_lo = a_rd + le_c * cfg.kd_low * enow[1] * jnp.cos(enow[0])
                    a_r = jnp.where(cy > 0, a_up, a_lo)
                    if fy:
                        # no yaw: the stopped axis held near zero (feedback-linearised) and the hand centred
                        # directly while the pole is below about 60 deg from upright (the two-axis model's law)
                        a_r = (-cfg.kp_tilt_fy * enow[0] - cfg.kd_tilt_fy * enow[1] - f0) / jnp.minimum(br, -0.3 / le_c) \
                            - cfg.kp_r_fy * (rr - r0) - cfg.kd_r_fy * v_r
                        if cfg.sw_damp_low:
                            a_r = jnp.where(cy > 0, a_r, -cfg.kp_r * (rr - r0) - cfg.kd_r * v_r
                                            + le_c * cfg.kd_low_fy * enow[1] * jnp.cos(enow[0]))
                    a_sw = a_r * er_ + a_t * et_
                    swdbg = jnp.stack([a_r, a_t, tx_ref, rr, E, Om, ref[:, 2] @ er_, ref[:, 2] @ et_])
                    j_sw = (a_sw - ref[:, 2]) / cfg.tau_sw
                    if fy:
                        # nearer the top the stopped axis is an inverted pendulum: holding its lean alone drifts
                        # the hand to an edge, so the LQR's own out-axis takes it, about home (it moves the hand
                        # through the lean); the sideways axis stays with the swing law
                        j_sw = j_sw.at[0].set(jnp.where(cy > cfg.lqr_out_above, -(z5[0] @ K5), j_sw[0]))
                    j = jnp.where(held, j_hand, jnp.where(mode == 1, j_bal, j_sw))
                    # the path's lags wait at the hand while swinging, so the catch starts from rest
                    yf = jnp.where(mode == 1, yf, jnp.tile(ref[:, 0], (6, 1)))
                j = jnp.clip(j, -cfg.j_max, cfg.j_max)
                # -- the reference this cycle and its next state
                pxy, vxy, axy = ref[:, 0], ref[:, 1], ref[:, 2]
                a_next = jnp.clip(axy + j * T, -cfg.a_max, cfg.a_max)
                # workspace guard, in polar coordinates about the base axis (r out from J1, phi = J1):
                # the hand may approach each edge only as fast as it can stop there at a_brake
                a_next = guard(pxy, vxy, a_next)
                jj = (a_next - axy) / T
                if snap:        # while balancing the jerk state runs on; otherwise it follows the jerk applied
                    bal_ = ~failed & ~held & (mode == 1)
                    jb = jnp.where(bal_, jnp.clip(c['jb'] + T * sn, -cfg.j_max, cfg.j_max), jj)
                v_next = vxy + axy * T + jj * T ** 2 / 2
                p_next = pxy + vxy * T + axy * T ** 2 / 2 + jj * T ** 3 / 6
                p_next, v_next = clamp(p_next, v_next)
                ref_next = jnp.stack([p_next, v_next, a_next], 1)
                # -- joints
                target = home + jnp.array([pxy[0], pxy[1], 0.0])
                qf = K_.ik(target, c['qf'], 2)
                qd_f, qdd_f = K_.rates(qf, jnp.array([vxy[0], vxy[1], 0.0]), jnp.array([axy[0], axy[1], 0.0]))
                q_des, qd_des, qdd_des = K_.full(qf), K_.full_rate(qd_f), K_.full_rate(qdd_f)
                if cfg.feedforward:
                    di = mjx.inverse(idmx, d_id0.replace(qpos=q_des, qvel=qd_des, qacc=qdd_des))
                else:
                    di = mjx.inverse(idmx, d_id0.replace(qpos=q_des, qvel=0 * qd_des, qacc=0 * qdd_des))
                tau_ff = unit * di.qfrc_inverse[:7]
                if cfg.ff_pole == 'free' and swing:
                    # the free pole's force at any angle (m l_c u''); near upright it is the line below
                    Fl = pole_force(enow, Rl @ axy, Om)
                    Fc_bal = -mp * lcle * axy + mp * G * lcle * xnow[0::2]
                    Fc3 = jnp.where(mode == 1, jnp.concatenate([Fc_bal, jnp.zeros(1)]),
                                    jnp.concatenate([Rl.T @ Fl[:2], Fl[2:]]))
                    tau_ff = tau_ff + unit * (jac_pivot(q_des).T @ Fc3)
                elif cfg.ff_pole == 'free':
                    # a free pole passes m (1 - l_c/l_e) a + m g (l_c/l_e) tilt, not the point mass's m a
                    Fc = -mp * lcle * axy + mp * G * lcle * xnow[0::2]
                    tau_ff = tau_ff + unit * (jac_pivot(q_des)[:2].T @ Fc)
                u_ff = tau_ff - controller.gravity(p.ctrl, q_des)
                e = (u_ff + kd / T * c['e']) / (kp + kd / T)
                # damping injected through the reference: the PID's P term then adds -c (v - qd_des)
                qref = q_des + e - inj * (s.ctrl.v - qd_des) / kp
                # -- a push on the pole top (pushes: (n, 5) [t0, dur, Fx, Fy, Fz])
                tpush = rt0 + hold * T if cfg.routine_clock else tk
                on = (tpush >= pushes[:, 0]) & (tpush < pushes[:, 0] + pushes[:, 1])
                Fw = (on[:, None] * pushes[:, 2:5]).sum(0)
                d = s.data
                ptop = d.xpos[pole] + d.xmat[pole] @ jnp.array([0.0, 0.0, r_top])
                xf = jnp.zeros((d.xfrc_applied.shape[0], 6)).at[pole].set(
                    jnp.concatenate([Fw, jnp.cross(ptop - d.xipos[pole], Fw)]))
                d = d.replace(xfrc_applied=xf)
                # held: the operator holds the pole at its start tilt
                frozen = held & (not cfg.hold_free)
                d = d.replace(qpos=jnp.where(frozen, d.qpos.at[pq].set(c0['tilt']), d.qpos),
                              qvel=jnp.where(frozen, d.qvel.at[pd].set(0.0), d.qvel))
                s, lg = simv.cycle(p, s._replace(data=d), qref)
                d = s.data
                # -- camera: frames at t_{k+1} - 1 ms and t_{k+1}
                mk = d.site_xpos[sites[:2]]
                t1 = 2 * (k + 1)                                                    # ms
                key, k1, k2 = jax.random.split(c['key'], 3)
                if force:
                    # the sensor's reading (tool axes, with its errors), tared while the pole is held at rest
                    se = {kk: c[kk] for kk in ('se_scale', 'se_rot', 'se_drift', 'sa_scale', 'sa_bias', 'sa_rot')}
                    ar = FT_AR * c['ar'] + sig_f * jax.random.normal(k1, (3,))
                    yv = (c['se_rot'] @ d.sensordata[:3]) * c['se_scale'] + c['se_drift'] * (tk + T) + ar
                    yv = jnp.round(yv * 256) / 256
                    Re, _ = kin.fk(lg['q'])                                         # the tool from the encoders
                    in_tare = held & (k >= hold // 2)
                    if cfg.ft_acc == 'imu':     # the accelerometer: a + g in tool axes, 2 g at most
                        av = jnp.clip((se['sa_rot'] @ d.sensordata[3:6]) * se['sa_scale'] + se['sa_bias']
                                      + cfg.acc_noise * jax.random.normal(k2, (3,)), -2 * G, 2 * G)
                    else:
                        av = Re.T @ (jnp.concatenate([axy, jnp.zeros(1)]) + G * ZH)
                    tsum, tn = c['tsum'] + jnp.where(in_tare, jnp.concatenate([yv, av]), 0.0), c['tn'] + in_tare
                    ybar, abar = tsum[:3] / jnp.maximum(tn, 1), tsum[3:] / jnp.maximum(tn, 1)
                    sgn = jnp.where(ybar @ abar < 0, -1.0, 1.0)                     # the sensor's sign convention
                    # at rest the sensor carries all beyond it, and the accelerometer reads gravity, whose direction
                    # in the tool the encoders give: its offset and the tilt of its axes go into a_off (the tool
                    # keeps its orientation, so gravity stays where it was in the accelerometer's axes)
                    g_t = G * (Re.T @ ZH)
                    a_off = jnp.where(tn > 0, abar - g_t, 0.0)
                    bias = ybar - sgn * (m_rig + mp) * g_t
                    # along the pole: the reading less what moves with the hand and the pole's force across itself
                    wv = Re @ (av - a_off)
                    Fp = Re @ (sgn * (yv - bias)) - m_eff * wv
                    bz = c['bz']
                    Fp = Fp - jnp.cross(jnp.stack([-bz[1], bz[0], 0.0]), Fp)        # the direction's lasting error, as a small turn
                    nF = jnp.linalg.norm(Fp)
                    if swing:       # the pole's direction as the filter has it (hand frame: out, side, up)
                        uh = u_of(jnp.stack([enow[0], enow[2]]))
                        upred = jnp.where(mode == 0, jnp.concatenate([Rl.T @ uh[:2], uh[2:]]), ZH)
                    else:
                        upred = ZH
                    dvf = jnp.where(Fp @ upred < 0, -1.0, 1.0) * Fp / jnp.maximum(nF, 1e-6)
                    # the LQR holds a tilt error b with the hand off by -(K_tilt / K_p) b
                    live = ~held & ~failed & ((mode == 1) if swing else True)
                    bz = jnp.clip(bz - T * cfg.ft_ki * (K[2] / K[0]) * jnp.where(live, pxy - tgt, 0.0), -0.06, 0.06)
                    if swing:
                        ffb = jnp.roll(ffb, 2, 0).at[1].set(0.0).at[0].set(jnp.concatenate([Fp, wv, 1.0 * ~held[None]]))
                    else:
                        ffb = c['ffb']
                    dv = jnp.stack([dvf, dvf])
                    keep = jnp.array([False, True]) & ~held & (nF > cfg.ft_min * mp * G)
                else:
                    noise = jax.random.normal(k1, (2, 2, 3)) @ Lc.T                    # (frame, marker, xyz)
                    keep = jax.random.uniform(k2, (2,)) >= cfg.drop
                    mids = jnp.stack([0.5 * (c['mk'] + mk), mk]) + noise
                    dv = mids[:, 1] - mids[:, 0]
                zz = jnp.stack([jnp.arctan2(dv[:, 0], dv[:, 2]), jnp.arctan2(dv[:, 1], dv[:, 2])], 1)
                isf = keep if force else jnp.array([(t1 - 1) % FR == 0, t1 % FR == 0]) & keep
                zb = jnp.roll(zb, 2, 0).at[1].set(zz[0]).at[0].set(zz[1])
                if swing:
                    dl = jnp.concatenate([dv[:, :2] @ Rl.T, dv[:, 2:]], 1)              # (frame, [radial, side, z])
                    zf = jnp.stack([jnp.arctan2(dl[:, 0], jnp.hypot(dl[:, 1], dl[:, 2])), jnp.arctan2(dl[:, 1], dl[:, 2])], 1)
                    zfb = jnp.roll(zfb, 2, 0).at[1].set(zf[0]).at[0].set(zf[1])
                vb = jnp.roll(vb, 2, 0).at[1].set(isf[0]).at[0].set(isf[1])
                ub = jnp.roll(ub, 2, 0).at[1].set(axy + j * 0.5 * MS).at[0].set(axy + j * 1.5 * MS)
                # -- book-keeping
                tl, mag = tilt(d)
                if swing:
                    failed = failed | ~jnp.isfinite(mag)
                else:
                    failed = failed | (mag > cfg.fail_tilt) | ~jnp.isfinite(mag)
                u = lg['tau'] - controller.gravity(p.ctrl, lg['q'])
                c = dict(s=s, e=e, ref=ref_next, qf=qf, x=x, P=P, ub=ub, zb=zb, vb=vb, mk=mk, key=key, failed=failed, yf=yf,
                         mode=mode)
                if snap:
                    c.update(jb=jb)
                if force:
                    c.update(ar=ar, tsum=tsum, tn=tn, bz=bz, ffb=ffb, **se)
                if swing:
                    c.update(xe=xe, Pe=Pe, zfb=zfb, pc=pc, tc=tc, e_adj=e_adj, t_adj=t_adj, wyp=enow[3], typ=ty_w, E_lo=E_lo,
                             rt=rt0 + T * ((mode == 1) & (tk - tc > cfg.t_settle) & ~held))
                else:
                    c.update(rt=rt0)
                out = dict(tilt=tl, mag=mag, est=xnow[0::2], est_rate=xnow[1::2], pivot=d.site_xpos[sites[2]],
                           pref=pxy, q=lg['q_true'], qd=d.qvel[sim.dadr], u=u, failed=failed, pq=d.qpos[pq],
                           yref=yf[-1], zref=zr, mode=mode, rclock=rt0, polez=d.xmat[pole][:, 2],
                           enow=enow if swing else jnp.zeros(4), swdbg=swdbg if swing else jnp.zeros(8),
                           qerr=lg['q'] - q_des, qv=lg['dq'], jcmd=j, zm=zz[1], nF=nF if force else jnp.zeros(()), dvm=dv[1], val=isf[1],
                           bz=bz if force else jnp.zeros(2))
                if swing:
                    out.update(e_adj=e_adj, E_lo=E_lo)
                return c, out

            return f

        def one(p, fr, dm, pushes, c0, xs):
            c, out = jax.lax.scan(make_f(p, fr, dm, pushes, c0), c0['c'], xs)
            return c, out

        self._make_f = make_f
        self._one = one
        self.chunk = jax.jit(jax.vmap(one, in_axes=(0, 0, 0, 0, 0, None)))

    # ------------------------------------------------------------------ host
    def init(self, seed=0):
        cfg, B = self.cfg, self.B
        rng = np.random.default_rng(seed)
        q0 = np.asarray(self.kin.full(jnp.asarray(self.home_qf)))
        phi = rng.uniform(0, 2 * np.pi, B)
        tilt0 = np.stack([cfg.tilt0 * np.cos(phi), cfg.tilt0 * np.sin(phi)], 1)
        if cfg.swing_up:                       # hanging below the post, hang0 off straight down (gimbal angles)
            tilt0 = np.stack([np.zeros(B), np.where(rng.uniform(size=B) < 0.5, -1, 1) * (np.pi - cfg.hang0)], 1)
        m = self.sim.model
        states, cs = [], []
        qpos = np.zeros((B, m.nq))
        qpos[:, :7] = q0
        qpos[:, np.asarray(self.pq)] = tilt0
        s = jax.jit(jax.vmap(lambda pp, b: self.sim.init(pp, jnp.asarray(q0), qpos=b)))(self.params, jnp.asarray(qpos))
        mk = s.data.site_xpos[:, np.asarray(self.sites[:2])]
        P0 = jnp.asarray(np.diag([0.05 ** 2, 0.3 ** 2, 0.05 ** 2, 0.3 ** 2]))
        keys = jax.random.split(jax.random.PRNGKey(seed + 12345), B)
        c = dict(s=s, e=jnp.zeros((B, 7)), ref=jnp.zeros((B, 2, 3)), qf=jnp.tile(jnp.asarray(self.home_qf), (B, 1)),
                 x=jnp.zeros((B, 4)), P=jnp.tile(P0, (B, 1, 1)), ub=jnp.zeros((B, NBUF, 2)), zb=jnp.zeros((B, NBUF, 2)),
                 vb=jnp.zeros((B, NBUF), bool), mk=mk, key=keys, failed=jnp.zeros(B, bool), yf=jnp.zeros((B, 6, 2)),
                 mode=jnp.full(B, 0 if cfg.swing_up else 1), rt=jnp.zeros(B))
        if len(self.K) == 6:
            c.update(jb=jnp.zeros((B, 2)))
        if cfg.sense == 'force':
            c.update(ar=jnp.zeros((B, 3)), tsum=jnp.zeros((B, 6)), tn=jnp.zeros(B), bz=jnp.zeros((B, 2)), ffb=jnp.zeros((B, NBUF, 7)), **self.se)
        if cfg.swing_up or cfg.recover:
            dv = np.asarray(mk[:, 1] - mk[:, 0])
            tx, ty = np.arctan2(dv[:, 0], np.hypot(dv[:, 1], dv[:, 2])), np.arctan2(dv[:, 1], dv[:, 2])
            if cfg.sense == 'force' and cfg.swing_up:       # no camera: the filter starts from a pole hanging straight down
                tx, ty = 0 * tx, np.sign(ty) * np.pi
            c.update(pc=jnp.zeros((B, 2)), tc=jnp.full(B, -1e9),
                     xe=jnp.asarray(np.stack([tx, 0 * tx, ty, 0 * ty], 1)),
                     Pe=jnp.tile(jnp.asarray(np.diag([1e-3, 1e-2, 1e-3, 1e-2])), (B, 1, 1)), zfb=jnp.zeros((B, NBUF, 2)),
                     e_adj=jnp.zeros(B), t_adj=jnp.zeros(B), wyp=jnp.zeros(B), typ=jnp.zeros(B), E_lo=jnp.full(B, -2.0))
        return dict(c=c, tilt=jnp.asarray(tilt0))

    def run(self, seconds, pushes=None, seed=0, chunk_s=2.0, decimate=5, keep=('tilt', 'est', 'pivot', 'pref', 'q', 'mag', 'failed')):
        """pushes: (B, n, 5) [t0, dur, Fx, Fy, Fz] (N, at the pole top). Returns per-arm metrics and
        decimated logs."""
        B = self.B
        c0 = self.init(seed)
        if pushes is None:
            pushes = np.zeros((B, 1, 5))
            pushes[:, 0, 0] = 1e9
        pushes = jnp.asarray(pushes, float)
        n_chunk = int(round(chunk_s / T))
        n_total = int(round(seconds / T))
        acc = Acc(B, np.asarray(self.params.ctrl.u_limit[0]), self.home)
        logs = {k: [] for k in keep}
        c = c0['c']
        k0 = 0
        while k0 < n_total:
            n = min(n_chunk, n_total - k0)
            ks = jnp.arange(k0, k0 + n)
            c, out = self.chunk(self.params, self.fric, self.damp, pushes, dict(c=c, tilt=c0['tilt']), ks)
            out = jax.tree_util.tree_map(np.asarray, out)
            acc.add(out, ks * T + T, hold=self.cfg.hold_s)
            for kk in keep:
                logs[kk].append(out[kk][:, ::decimate])
            k0 += n
        logs = {k: np.concatenate(v, 1) for k, v in logs.items()}
        logs['t'] = (np.arange(n_total)[::decimate] + 1) * T
        return acc.result(), logs


class Acc:
    """Running per-arm metrics (balanced phase only: after the hold, before a fall)."""

    def __init__(self, B, u_limit, home):
        self.B, self.u_limit, self.home = B, u_limit, home
        self.fall = np.full(B, np.inf)
        self.n = np.zeros(B)
        self.s_tilt2 = np.zeros(B)
        self.s_err2 = np.zeros(B)
        self.max_tilt = np.zeros(B)
        self.max_exc = np.zeros(B)
        self.s_exc2 = np.zeros(B)
        self.peak_qd = np.zeros((B, 7))
        self.peak_u = np.zeros((B, 7))
        self.sat = np.zeros((B, 7))
        self.limit = np.zeros(B)
        self.T = 0.0

    def add(self, out, t, hold):
        from wam_sim.arm import RANGES
        f = out['failed']
        first = np.where(f.any(1), np.argmax(f, 1), -1)
        for b in range(self.B):
            if first[b] >= 0 and not np.isfinite(self.fall[b]):
                self.fall[b] = t[first[b]]
        ok = (~f) & (t[None] > hold)
        okf = ok.astype(float)
        self.n += okf.sum(1)
        tilt = out['mag']
        self.s_tilt2 += (tilt ** 2 * okf).sum(1)
        err = np.linalg.norm(out['est'] - out['tilt'], axis=-1)
        self.s_err2 += (err ** 2 * okf).sum(1)
        self.max_tilt = np.maximum(self.max_tilt, np.where(ok, tilt, 0).max(1))
        exc = np.linalg.norm(out['pivot'][..., :2] - self.home[:2], axis=-1)
        self.max_exc = np.maximum(self.max_exc, np.where(ok, exc, 0).max(1))
        self.s_exc2 += (exc ** 2 * okf).sum(1)
        self.peak_qd = np.maximum(self.peak_qd, np.where(ok[..., None], np.abs(out['qd']), 0).max(1))
        u = np.where(ok[..., None], np.abs(out['u']), 0)
        self.peak_u = np.maximum(self.peak_u, u.max(1))
        self.sat += (u >= self.u_limit - 1e-9).sum(1)
        q = out['q']
        self.limit += (((q < RANGES[:, 0]) | (q > RANGES[:, 1])).any(-1) & ok).sum(1)
        self.T = t[-1]

    def result(self):
        n = np.maximum(self.n, 1)
        return dict(fall_time=self.fall, balanced=~np.isfinite(self.fall), seconds=self.T,
                    tilt_rms=np.sqrt(self.s_tilt2 / n), tilt_max=self.max_tilt, est_err_rms=np.sqrt(self.s_err2 / n),
                    exc_rms=np.sqrt(self.s_exc2 / n), exc_max=self.max_exc, peak_qd=self.peak_qd,
                    peak_u=self.peak_u, u_frac=self.peak_u / self.u_limit, sat_cycles=self.sat,
                    limit_cycles=self.limit)
