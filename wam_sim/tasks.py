"""More tasks, as examples of what a task can be. Reach is in env.py.

    Env(Carry(), 4096, arm='wam7', **Carry.sim_options)
"""
import jax
import jax.numpy as jnp

from .env import Reach

TRAY = 0.14          # m, half the side of the tray
BALL = 0.03          # m, the ball's radius


class Carry(Reach):
    """A waiter: bring a tray to a random point with a loose ball on it. For the 7-joint arms."""
    seconds = 4.0
    build = dict(
        tool_extra='<geom name="tray" type="box" size="%g %g .004" pos="0 0 .03" mass=".25" rgba=".93 .93 .95 1" contype="2" conaffinity="2" friction=".6"/>'
                   '<site name="tray" pos="0 0 .034"/><geom type="cylinder" size=".02 .011" pos="0 0 .015" mass=".05" rgba=".25 .27 .3 1"/>' % (TRAY, TRAY),
        extra_worldbody='<body name="ball" pos="0 0 3"><freejoint/><geom name="ball" type="sphere" size="%g" mass=".06" rgba=".95 .45 .1 1"'
                        ' contype="2" conaffinity="2" friction=".6"/></body>' % BALL)
    sim_options = dict(contact=True, iterations=4)
    mark = (0, 0, 0.034 + BALL)                                    # draw the goal where the ball should be, not inside the hand

    def start(self, key, home):
        pose = jnp.array([0.0, 0.5, 0.0, 0.6, 0.0, -1.1, 0.0])        # the hand faces up, and can tilt either way
        turn = jnp.array([1.0, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05])   # anywhere on the arc, so that it learns to go from goal to goal
        return pose + turn * jax.random.uniform(key, (7,), minval=-1, maxval=1)

    def place(self, key, data):
        """The objects' positions at the start: the ball at rest somewhere on the tray."""
        tray = self.sim.model.site('tray').id
        at = jnp.append(jax.random.uniform(key, (2,), minval=-0.05, maxval=0.05), BALL + 0.001)
        return jnp.concatenate([data.site_xpos[tray] + data.site_xmat[tray].reshape(3, 3) @ at, jnp.array([1.0, 0, 0, 0])])

    def goal(self, key):
        """On an arc in front of the arm: about all it can reach from the start with the tray level throughout."""
        angle, radius, height = jax.random.uniform(key, (3,), minval=jnp.array([-1.0, 0.43, 1.61]), maxval=jnp.array([1.0, 0.57, 1.69]))
        return jnp.array([radius * jnp.cos(angle), radius * jnp.sin(angle), height])

    def command(self, v, action):
        return v.ref + 0.02 * jnp.clip(action, -1, 1)               # up to 1 rad/s

    def ball(self, v):
        """The ball's place on the tray and its velocity over it, in the tray's axes, and the tray's tilt."""
        tray, body = self.sim.model.site('tray').id, self.sim.model.body('ball').id
        R = v.data.site_xmat[tray].reshape(3, 3)
        at = R.T @ (v.data.qpos[self.sim.oadr[:3]] - v.data.site_xpos[tray])
        speed = R.T @ v.data.qvel[self.sim.model.body_dofadr[body]:][:3]
        return at, speed, R[2, :2]

    def observe(self, v):
        at, speed, tilt = self.ball(v)
        return jnp.concatenate([v.q, 0.3 * v.dq, 10 * (v.ref - v.q), 3 * (v.goal - v.hand), v.hand - jnp.array([0.5, 0, 1.65]),
                                10 * at, 2 * speed, 5 * tilt, v.action])

    def reward(self, v):
        far = jnp.linalg.norm(v.goal - v.hand)
        off = jnp.linalg.norm(self.ball(v)[0][:2])
        return 2.0 - 2.0 * far + jnp.exp(-(far / 0.05) ** 2) + jnp.exp(-(off / 0.05) ** 2) - 0.02 * jnp.sum(v.action ** 2)

    def failed(self, v):
        at = self.ball(v)[0]
        return (jnp.abs(at[:2]).max() > TRAY) | (jnp.abs(at[2]) > 0.1)      # the ball is off the tray
