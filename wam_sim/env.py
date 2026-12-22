"""Tasks for reinforcement learning. A Task says what the policy sees, does and is paid for, for one arm;
Env runs many arms at once, each a little different, and restarts them when an episode ends.

    env = Env(Reach(), 1024)                   # Env(Reach(), 1024, arm='wam4') for a 4-DOF arm
    state, obs = env.reset(key)
    state, obs, reward, terminated, truncated, last_obs = env.step(state, action)     # action (1024, joints), -1..1

wam_sim.gym and wam_sim.rsl wrap an Env for Gymnasium and rsl_rl.
"""
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from .sim import Sim, mjx


class View(NamedTuple):
    """What a task can use, for one arm (n = 4 or 7 joints)."""
    q: jnp.ndarray          # (n,) joint angles as the encoders read them
    dq: jnp.ndarray         # (n,) joint velocities as the controller estimates them
    tau: jnp.ndarray        # (n,) commanded torque, N m
    ref: jnp.ndarray        # (n,) the joint position the arm's controller is following
    hand: jnp.ndarray       # (3,) the flange, m
    goal: jnp.ndarray       # what the task's goal() drew
    action: jnp.ndarray     # the last action
    data: Any               # the whole mjx.Data, for anything else (sensordata, contacts, ...)


class Reach:
    """Bring the hand to a random point. Copy this class to make your own task."""
    actions = None                 # how many numbers the policy gives; None: one per joint
    seconds = 3.0                  # length of an episode
    hz = 50                        # actions per second
    torque = False                 # True: command() returns joint torques instead of positions
    build = {}                     # options for mjcf.build, e.g. dict(ft=True, tool=...)

    def start(self, key, home):
        return home + jax.random.uniform(key, home.shape, minval=-0.2, maxval=0.2)

    # def place(self, key, data): where the objects of `build` start, as their qpos; see tasks.Carry

    def goal(self, key):
        return jax.random.uniform(key, (3,), minval=jnp.array([0.35, -0.35, 1.2]), maxval=jnp.array([0.65, 0.35, 1.7]))

    def command(self, v, action):
        return v.ref + 0.03 * jnp.clip(action, -1, 1)               # up to 1.5 rad/s; Env keeps it off the stops

    def observe(self, v):
        return jnp.concatenate([v.q, 0.3 * v.dq, 10 * (v.ref - v.q), 3 * (v.goal - v.hand), v.hand - jnp.array([0.5, 0, 1.4])])

    def reward(self, v):
        far = jnp.linalg.norm(v.goal - v.hand)
        return 1.0 - 2.0 * far + jnp.exp(-(far / 0.05) ** 2) - 0.01 * jnp.sum(v.action ** 2)

    def failed(self, v):
        return jnp.array(False)


class State(NamedTuple):
    sim: Any
    view: View
    first: Any                     # where each arm starts again: (sim state, view)
    params: Any                    # each arm's own friction, delay, ...
    step: jnp.ndarray
    key: jnp.ndarray


class Env:
    def __init__(self, task, num_envs, arm='slax', drive='fitted', randomize=True, **sim):
        """arm: a folder of arms/, such as wam4, wam7 or slax. drive: 'fitted' (closest to the arm) or None (rigid, 2-3 times as fast). randomize: every arm different."""
        self.task, self.num_envs, self.randomize = task, num_envs, randomize
        self.sim = Sim(arm, drive=drive, build=task.build, **sim)
        self.site = self.sim.model.site('flange').id
        task.sim = self.sim                                       # for a task that looks at more than its View
        self.num_actions = task.actions or self.sim.dof
        self.lo, self.hi = jnp.asarray(self.sim.arm.ranges.T) + jnp.array([[0.05], [-0.05]])        # rad, clear of the stops
        self.cycles = round(500 / task.hz)
        self.steps = round(task.seconds * task.hz)
        self.reset, self.step = jax.jit(self._reset), jax.jit(self._step)
        shape = jax.eval_shape(self._reset, jax.random.PRNGKey(0))[1].shape
        self.num_obs = shape[-1]

    def _view(self, s, q, dq, tau, ref, goal, action):
        return View(q, dq, tau, ref, s.data.site_xpos[self.site], goal, action, s.data)

    def _new(self, key):
        k = jax.random.split(key, 4 if hasattr(self.task, 'place') else 3)
        p = self.sim.params()
        p = self.sim.randomize(k[0], p) if self.randomize else p
        q0 = self.task.start(k[1], self.sim.home)
        s = self.sim.init(p, q0)
        if hasattr(self.task, 'place'):
            qpos = s.data.qpos.at[self.sim.oadr].set(self.task.place(k[3], s.data))
            s = s._replace(data=mjx.forward(self.sim.mx, s.data.replace(qpos=qpos)))
        s, log = self.sim.cycle(p, s, q0)
        return p, s, self._view(s, log['q'], log['dq'], log['tau'], q0, self.task.goal(k[2]), jnp.zeros(self.num_actions))

    def _reset(self, key):
        k = jax.random.split(key, self.num_envs + 1)
        p, s, v = jax.vmap(self._new)(k[1:])
        return State(s, v, (s, v), p, jnp.zeros(self.num_envs, int), k[0]), jax.vmap(self.task.observe)(v)

    def _act(self, p, s, v, action):
        cmd = self.task.command(v, action)
        cmd = cmd if self.task.torque else jnp.clip(cmd, self.lo, self.hi)

        def cycle(s, i):
            if self.task.torque:
                return self.sim.cycle(p, s, v.ref, u_cmd=cmd)
            return self.sim.cycle(p, s, v.ref + (cmd - v.ref) * (i + 1) / self.cycles)     # a straight line, no steps
        s, log = jax.lax.scan(cycle, s, jnp.arange(self.cycles))
        ref = v.ref if self.task.torque else cmd
        return s, self._view(s, log['q'][-1], log['dq'][-1], log['tau'][-1], ref, v.goal, action)

    def _step(self, state, action):
        s, v = jax.vmap(self._act)(state.params, state.sim, state.view, action)
        last, reward = jax.vmap(self.task.observe)(v), jax.vmap(self.task.reward)(v)
        ok = jnp.isfinite(last).all(1) & jnp.isfinite(reward)
        terminated = jax.vmap(self.task.failed)(v) | ~ok
        truncated = (state.step + 1 >= self.steps) & ~terminated
        done = terminated | truncated
        key, k = jax.random.split(state.key)
        s0, v0 = state.first
        v0 = v0._replace(goal=jax.vmap(self.task.goal)(jax.random.split(k, self.num_envs)))
        pick = lambda a, b: jnp.where(done.reshape((-1,) + (1,) * (a.ndim - 1)), a, b)
        s, v = jax.tree.map(pick, (s0, v0), (s, v))
        state = State(s, v, state.first, state.params, jnp.where(done, 0, state.step + 1), key)
        return state, jax.vmap(self.task.observe)(v), jnp.where(ok, reward, 0.0), terminated, truncated, jnp.nan_to_num(last)
