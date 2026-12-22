"""A WAM in MJX: physics at 2 kHz (the built MJCF), the cable friction
elements stepping with it, and libbarrett's position controller at 500 Hz.

Per 2 ms cycle: the controller reads the (quantised) encoders and computes a
torque; the torque reaches the joints `delay` physics steps later and is held
for one cycle (zero-order hold, as the pucks hold the last command). Every
physics step the friction elements move with the joints and their torque, plus
the offsets, acts against the arm. Everything is jit-able and vmap-able
(domain randomisation = a batch of Params).

Sim(elastic=True): motors 1-4 are their own DOFs on joint-space springs
(mjcf.build(elastic=True)). The encoders, the controller's torque, the motor
friction elements, cogging and offsets are then on the motors; the J2/J3 bank
stays on the links. arm_q is still the links; motor_q is what the encoders see.

Sim(drive='fitted'): the elastic drive with the values of the arm's drive.json: springs, damping and rotors
fitted to chirps, dry friction in the wrist's motors, and the speed at which motors 1-4 run out of torque.
"""
import contextlib
import io
from typing import NamedTuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):     # mjx prints that Warp is missing; it is not needed here
    from mujoco import mjx

from . import HOME, controller, friction, mjcf
from .arm import Arm, T_CTRL


class Params(NamedTuple):
    fric: friction.Params
    ctrl: controller.Params
    unit: jnp.ndarray          # commanded / real torque the model was built with
    gain: jnp.ndarray          # (7,) extra factor on the delivered torque (1 = the built unit)
    armature: jnp.ndarray      # (7,) motor rotor inertias, kg m^2 at the motor (the tendons)
    delay: jnp.ndarray         # physics steps from a command to the joints (int)
    stiffness: jnp.ndarray = None   # (4,) elastic drive, N m/rad per joint J1-J4 (None: rigid)
    damping: jnp.ndarray = None     # (4,) elastic drive, N m s/rad
    wrist_level: jnp.ndarray = None  # (3,) factor on the friction of motors 5-7 (None: as built)
    top_speed: jnp.ndarray = None   # (4,) motors 1-4: speed at which no torque is left, rad/s at the motor (None: no limit)
    stall: jnp.ndarray = None       # (4,) motors 1-4: torque limit at rest that falls to 0 at top_speed, commanded N m


def arm_corrections(arm: Arm):
    """What the arm's held-out data adds to the fit (arm.json: offset_add, cogging_scale; for slax see
    arms/slax/README.md), as friction.params scale entries."""
    return dict(offset_add=arm.offset_add, cog=arm.cogging_scale)


def unit_joints(arm: Arm):
    """Commanded / real torque per joint (7,): what a controller's feedforward multiplies the real torque by."""
    return arm.unit / arm.gain


def drive_args(arm: Arm):
    """What mjcf.build needs for the arm's fitted drive (drive.json)."""
    v = arm.drive
    return dict(elastic=True, stiffness=np.array(v['stiffness']), damping_ratio=np.array(v['damping_ratio'], float),
                rotor=(v['motor_rotor'],) * 4, wrist_friction=v['wrist_friction'] if arm.dof > 4 else None, stop=v.get('stop'))


# Domain randomisation ranges, each from a measurement (see README):
RANGES = dict(
    gain=([0.95, 0.90, 0.85, 0.95, 0.8, 1.0, 0.8], [1.10, 1.05, 1.10, 1.30, 1.3, 1.45, 1.3]),  # torque unit spread (J6 about slax's 1.21)
    friction=(0.9, 1.25),        # sliding level real/model 0.95-1.21 (slow battery)
    slip=(1.0, 2.0),             # real rise after a reversal is 0.54-0.79 of the model's: softer elements
    j1_offset=(0.0, 0.70),       # J1 standing torque, N m: +0.41 to +0.67 on 11-22 Nov, none in the fast runs of 12 Nov
    offset=(-0.1, 0.1),          # J2-J4, N m added
    extra_rotor=(0.0, 2e-4),     # kg m^2 added at motors 1-4: in-band inertia 1.2-1.8x the model's (a proxy)
    wrist_rotor=([0.5e-5, 0.5e-5, 1e-6], [3e-5, 3e-5, 8e-6]),  # kg m^2, J5-J7 motors, not measured; J7's is smaller
    delay=(1, 6),                # physics steps (0.5-3 ms) from a command to the joints
    cog=(0.5, 1.5),              # size of the measured cogging; its phase is drawn per motor (a new zerocal moves it)
)
# Elastic drive: the in-band inertia now comes from the springs, so no extra rotor.
ELASTIC_RANGES = dict(RANGES, extra_rotor=(0.0, 0.0),
                      stiffness=([3000.0, 20000.0, 3000.0, 3000.0], [8000.0, 60000.0, 8000.0, 8000.0]),  # N m/rad, J1-J4
                      damping_ratio=(0.03, 0.3))    # of the rotor-on-spring mode: not measured


class State(NamedTuple):
    data: mjx.Data
    fric: friction.State
    ctrl: controller.State
    tau_now: jnp.ndarray       # the last command (acts until the new one arrives)


class Sim:
    def __init__(self, name='slax', unit=None, timestep=0.0005, contact=False, xml=None, elastic=False, now=False,
                 drive=None, build=None, iterations=None):
        """elastic: build the elastic drive (an xml given is elastic if it has rotor joint r1).
        now: the controller of the arm's configuration today (arm.json "config_now"), not the fit's.
        drive: 'fitted' builds the elastic drive with the values of the arm's drive.json (an xml given
        must have been built with mjcf.build(**drive_args(arm))).
        build: more options for mjcf.build, e.g. dict(ft=True, tool=...).
        iterations: MuJoCo's solver iterations. By default as few as give the same motion as its 100 (3, or 8
        with dry friction), about twice as fast on a GPU; its own setting stays for an xml given or with contacts."""
        self.arm = Arm(name, now=now)
        unit = self.arm.unit if unit is None else unit
        if drive not in (None, 'fitted'):
            raise ValueError("drive is None or 'fitted'")
        if drive and not self.arm.drive:
            raise ValueError('arms/%s has no drive.json' % name)
        self.drive = self.arm.drive if drive else None
        kw = drive_args(self.arm) if drive else dict(elastic=elastic)
        self.xml = xml or mjcf.build(name, unit=unit, timestep=timestep, meshes=False, **dict(kw, **(build or {})))
        self.build, self.given = dict(build or {}), xml is not None
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        if not contact:
            self.model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        m = self.model
        if iterations is None and xml is None and not contact:
            iterations = 8 if (m.dof_frictionloss > 0).any() or (m.tendon_frictionloss > 0).any() else 3
        if iterations is not None:
            m.opt.iterations, m.opt.ls_iterations = iterations, min(iterations + 5, m.opt.ls_iterations)
        self.mx = mjx.put_model(m)
        self.sub = int(round(T_CTRL / timestep))
        self.unit = unit
        # the arm's joints wherever they sit in the model (a task may add free bodies, e.g. a ball)
        self.dof = n = self.arm.dof
        self.home = jnp.asarray(HOME[:n])
        ids = [self.model.joint('j%d' % k).id for k in range(1, n + 1)]
        self.qadr = jnp.asarray([int(self.model.jnt_qposadr[i]) for i in ids])
        self.dadr = jnp.asarray([int(self.model.jnt_dofadr[i]) for i in ids])
        self.nv = self.model.nv
        names = [self.model.joint(i).name for i in range(self.model.njnt)]
        self.elastic = 'r1' in names
        self.ranges = ELASTIC_RANGES if self.elastic else RANGES
        if self.drive:
            self.ranges = dict(ELASTIC_RANGES, **self.drive['ranges'])
            self.wrist_ten = np.array([self.model.tendon('m%d' % k).id for k in range(5, n + 1)], int)
            self.wrist_dof = np.asarray(self.dadr[4:6])
        self.ranges = dict(self.ranges, **self.arm.own_ranges)
        if self.elastic:
            rid = [self.model.joint('r%d' % k).id for k in range(1, 5)]
            self.radr = jnp.asarray([int(self.model.jnt_qposadr[i]) for i in rid])
            self.rdadr = jnp.asarray([int(self.model.jnt_dofadr[i]) for i in rid])
            self.mten = jnp.asarray([self.model.tendon('m%d' % k).id for k in range(1, n + 1)])
            self.eten = jnp.asarray([self.model.tendon('e%d' % k).id for k in range(1, 5)])
            self.TM = jnp.asarray(self.arm.TM)
            self.Minv = jnp.asarray(np.linalg.inv(self.arm.TM))
        # positions of everything that is not the arm (objects), logged as 'objects' if there are any
        own = set(np.asarray(self.qadr).tolist()) | (set(np.asarray(self.radr).tolist()) if self.elastic else set())
        self.oadr = np.array([k for k in range(self.model.nq) if k not in own], int)

    def params(self, fric_scale=None, delay=2, count_phase=None, corrections=True) -> Params:
        """The nominal arm: the fit, plus the arm's corrections unless corrections=False (fric_scale
        entries override them)."""
        sc = arm_corrections(self.arm) if corrections else {}
        v = self.drive
        if v and corrections:
            sc.update(motor_w=np.array(v['friction_level']), slip=v['friction_slip'], offset_add=np.array(v['offset_add']))
        sc.update(fric_scale or {})
        if not self.elastic:
            return Params(fric=friction.params(self.arm, sc), ctrl=controller.params(self.arm, count_phase),
                          unit=jnp.asarray(self.unit), gain=jnp.asarray(self.arm.gain),
                          armature=jnp.asarray(self.model.tendon_armature), delay=jnp.asarray(delay))
        m = self.model
        return Params(fric=friction.params(self.arm, sc), ctrl=controller.params(self.arm, count_phase),
                      unit=jnp.asarray(self.unit), gain=jnp.asarray(self.arm.gain),
                      armature=jnp.asarray(m.tendon_armature[np.asarray(self.mten)]), delay=jnp.asarray(delay),
                      stiffness=jnp.asarray(m.tendon_stiffness[np.asarray(self.eten)]),
                      damping=jnp.asarray(m.tendon_damping[np.asarray(self.eten)]),
                      wrist_level=jnp.ones(3) if v and self.dof > 4 else None,
                      top_speed=jnp.asarray(v['motor_top_speed']) if v else None,
                      stall=jnp.asarray(v['motor_stall']) if v else None)

    def randomize(self, key, p: Params, ranges=None) -> Params:
        """One random arm around p (jit- and vmap-able: vmap over keys for a batch)."""
        ranges = self.ranges if ranges is None else ranges
        k, n = jax.random.split(key, 10), self.dof
        u = lambda kk, lo, hi, shape=(): jax.random.uniform(kk, shape, minval=jnp.asarray(lo), maxval=jnp.asarray(hi))
        f = p.fric
        level = u(k[0], *ranges['friction'], (4,))
        fric = f._replace(motor_w=f.motor_w * level[:, None],
                          joint_w=f.joint_w * level[1:3, None],
                          motor_slip=f.motor_slip * u(k[1], *ranges['slip']),
                          joint_slip=f.joint_slip * u(k[1], *ranges['slip']),
                          offset=f.offset.at[0].set(0.0) + jnp.concatenate(
                              [u(k[2], *ranges['j1_offset'], (1,)), u(k[3], *ranges['offset'], (3,))]),
                          cog=friction.shift_cog(f.cog, jax.random.uniform(jax.random.fold_in(key, 2), (4,), maxval=2 * jnp.pi))
                          * u(k[4], *ranges['cog']))
        ctrl = p.ctrl._replace(count_phase=jax.random.uniform(k[5], (n,)))
        arm = jnp.concatenate([p.armature[:4] + u(k[6], *ranges['extra_rotor'], (4,)), u(k[7], *(r[:n - 4] for r in ranges['wrist_rotor']), (n - 4,))])
        gain = u(k[8], *(r[:n] for r in ranges['gain']), (n,))
        delay = jax.random.randint(k[9], (), ranges['delay'][0], ranges['delay'][1] + 1)
        p = p._replace(fric=fric, ctrl=ctrl, gain=gain, armature=arm, delay=delay)
        if self.elastic:
            r = dict(ELASTIC_RANGES, **ranges)
            ke = jax.random.split(jax.random.fold_in(key, 1), 2)
            K = u(ke[0], *r['stiffness'], (4,))
            C = mjcf.drive_damping(K, arm[:4], u(ke[1], *r['damping_ratio'], (4,)), self.TM)
            p = p._replace(stiffness=K, damping=C)
        if self.drive:
            kd = jax.random.split(jax.random.fold_in(key, 3), 2)
            p = p._replace(top_speed=p.top_speed * u(kd[1], *ranges['top_speed']))
            if n > 4:
                p = p._replace(wrist_level=u(kd[0], *ranges['wrist_level'], (3,)))
        return p

    def limited(self, p: Params, tau, qd_motor):
        """The joint torque tau (7,) with motors 1-4 giving no more than they can at their speed (4,): the
        torque in the direction of motion falls in a straight line to zero at top_speed. Braking is not limited."""
        t = self.Minv.T @ tau[:4]
        cap = p.stall * jnp.clip(1.0 - jnp.abs(qd_motor) / p.top_speed, 0.0, 1.0)
        t = jnp.where(t * qd_motor > 0.0, jnp.clip(t, -cap, cap), t)
        return tau.at[:4].set(self.TM.T @ t)

    def init(self, p: Params, q0, tau0=None, hold=False, qpos=None) -> State:
        """Start at rest with the arm at q0 (7,). qpos: the whole model's initial qpos (other
        bodies, e.g. a ball), its arm entries overwritten by q0. tau0: the commanded torque acting
        at the start. hold: start the friction elements holding what tau0 leaves after gravity
        and the offsets (a logged standstill), instead of relaxed."""
        if self.elastic:
            return self._init_elastic(p, q0, tau0, hold, qpos)
        d = mjx.make_data(self.mx)
        full = d.qpos if qpos is None else jnp.asarray(qpos)
        d = d.replace(qpos=full.at[self.qadr].set(jnp.asarray(q0)))
        d = mjx.forward(self.mx, d)
        tau0 = jnp.zeros(self.dof) if tau0 is None else jnp.asarray(tau0)
        qa = d.qpos[self.qadr]
        fs = friction.init(p.fric, qa[:4])
        if hold:
            bias = np.asarray(d.qfrc_bias[self.dadr[:4]])
            need = (np.asarray(tau0[:4]) - float(p.unit) * bias - np.asarray(p.fric.offset)
                    - np.asarray(friction.cog_torque(p.fric, qa[:4])))
            fs, _ = friction.hold_state(p.fric, qa[:4], need)
        return State(data=d, fric=fs, ctrl=controller.init(self.dof), tau_now=tau0)

    def _init_elastic(self, p, q0, tau0, hold, qpos):
        """q0 is where the encoders read: the motors sit at TM q0 and the links sag from there
        by what the springs carry (gravity, and the J2/J3 bank when holding)."""
        d = mjx.make_data(self.mx)
        full = d.qpos if qpos is None else jnp.asarray(qpos)
        q0 = jnp.asarray(q0)
        qm = q0[:4]
        d = d.replace(qpos=full.at[self.qadr].set(q0).at[self.radr].set(self.TM @ qm))
        tau0 = jnp.zeros(self.dof) if tau0 is None else jnp.asarray(tau0)
        fs = friction.init(p.fric, qm)
        fj = jnp.zeros(4)
        for _ in range(3):
            d = mjx.forward(self.mx, d)
            bias = d.qfrc_bias[self.dadr[:4]]
            if hold:
                need = (np.asarray(tau0[:4]) - float(p.unit) * np.asarray(bias) - np.asarray(p.fric.offset)
                        - np.asarray(friction.cog_torque(p.fric, qm)))
                fs, _ = friction.hold_state(p.fric, qm, need)
                fj = friction.torque_split(p.fric, fs)[1]
            d = d.replace(qpos=d.qpos.at[self.qadr[:4]].set(qm - (bias + fj / p.unit) / p.stiffness))
        d = mjx.forward(self.mx, d)
        return State(data=d, fric=fs, ctrl=controller.init(self.dof), tau_now=tau0)

    def arm_q(self, d):
        return d.qpos[self.qadr]

    def motor_q(self, d):
        """The joint angles the encoders see (= arm_q when rigid)."""
        if not self.elastic:
            return d.qpos[self.qadr]
        return jnp.concatenate([self.Minv @ d.qpos[self.radr], d.qpos[self.qadr[4:]]])

    def cycle(self, p: Params, s: State, ref, qfrc_ext=None, u_cmd=None):
        """One 2 ms control cycle toward the joint reference ref (7,). qfrc_ext: optional extra
        generalised force (nv,), real units, e.g. a payload or a probe. u_cmd (7,): a joint torque
        commanded in place of the position loop's (controller.step). Returns (state, log)."""
        if self.elastic:
            return self._cycle_elastic(p, s, ref, qfrc_ext, u_cmd)
        cs, tau_cmd, qm, v = controller.step(p.ctrl, s.ctrl, s.data.qpos[self.qadr], ref, u_cmd)
        ext = jnp.zeros(self.nv) if qfrc_ext is None else qfrc_ext
        mx = self.mx.replace(tendon_armature=p.armature)

        def phys(i, carry):
            d, fs, tau_now = carry
            tau_act = jnp.where(i < p.delay, s.tau_now, tau_cmd)
            fric = friction.torque(p.fric, fs) + p.fric.offset                  # commanded units
            qfrc = jnp.zeros(self.nv).at[self.dadr[:4]].set(-fric / p.unit) + ext
            d = d.replace(ctrl=tau_act * p.gain, qfrc_applied=qfrc)
            d = mjx.step(mx, d)
            fs, _ = friction.update(p.fric, fs, d.qpos[self.qadr[:4]])
            return d, fs, tau_now

        d, fs, _ = jax.lax.fori_loop(0, self.sub, phys, (s.data, s.fric, s.tau_now))
        new = State(data=d, fric=fs, ctrl=cs, tau_now=tau_cmd)
        return new, dict(q=qm, dq=v, tau=tau_cmd, q_true=d.qpos[self.qadr], fric=friction.torque(p.fric, fs), **self._objects(d))

    def _cycle_elastic(self, p, s, ref, qfrc_ext, u_cmd=None):
        cs, tau_cmd, qm, v = controller.step(p.ctrl, s.ctrl, self.motor_q(s.data), ref, u_cmd)
        ext = jnp.zeros(self.nv) if qfrc_ext is None else qfrc_ext
        mx = self.mx.replace(tendon_armature=self.mx.tendon_armature.at[self.mten].set(p.armature),
                             tendon_stiffness=self.mx.tendon_stiffness.at[self.eten].set(p.stiffness),
                             tendon_damping=self.mx.tendon_damping.at[self.eten].set(p.damping))
        if p.wrist_level is not None:
            mx = mx.replace(tendon_frictionloss=mx.tendon_frictionloss.at[self.wrist_ten].multiply(p.wrist_level),
                            tendon_damping=mx.tendon_damping.at[self.wrist_ten].multiply(p.wrist_level),
                            dof_frictionloss=mx.dof_frictionloss.at[self.wrist_dof].multiply(p.wrist_level[:2]))

        def phys(i, carry):
            d, fs = carry
            tau_act = jnp.where(i < p.delay, s.tau_now, tau_cmd)
            if p.top_speed is not None:
                tau_act = self.limited(p, tau_act, d.qvel[self.rdadr])
            f_mot, f_link = friction.torque_split(p.fric, fs)                  # commanded units
            qfrc = (jnp.zeros(self.nv).at[self.rdadr].set(-self.Minv.T @ (f_mot + p.fric.offset) / p.unit)
                    .at[self.dadr[:4]].set(-f_link / p.unit) + ext)
            q_link = d.qpos[self.qadr[:4]]
            d = mjx.step(mx, d.replace(ctrl=tau_act * p.gain, qfrc_applied=qfrc))
            fs, _ = friction.update_split(p.fric, fs, self.Minv @ d.qpos[self.radr], d.qpos[self.qadr[:4]] - q_link)
            return d, fs

        d, fs = jax.lax.fori_loop(0, self.sub, phys, (s.data, s.fric))
        new = State(data=d, fric=fs, ctrl=cs, tau_now=tau_cmd)
        return new, dict(q=qm, dq=v, tau=tau_cmd, q_true=d.qpos[self.qadr], fric=friction.torque(p.fric, fs),
                         q_motor=self.motor_q(d), **self._objects(d))

    def _objects(self, d):
        return dict(objects=d.qpos[self.oadr]) if len(self.oadr) else {}

    def rollout(self, p: Params, s: State, refs):
        """Play a reference (n, 7) at 500 Hz: (final state, logs stacked)."""
        def f(st, r):
            return self.cycle(p, st, r)
        return jax.lax.scan(f, s, refs)
