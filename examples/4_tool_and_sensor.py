"""Put your own tool on the arm and read the force/torque sensor in the wrist."""
import jax
import jax.numpy as jnp
import numpy as np

from wam_sim import Sim, ft

tool = dict(m=0.8, c=[0, 0, 0.06], I=np.diag([1e-3, 1e-3, 5e-4]), h=0.1)       # kg, m and kg m^2 from the flange
sim = Sim('slax', drive='fitted', build=dict(tool=tool, ft=True))
arm, sensor = sim.params(), ft.params(sim.arm)
home = sim.home


def cycle(carry, key):
    state, s = carry
    state, _ = sim.cycle(arm, state, home)
    s, reading = ft.read(sensor, s, state.data.sensordata, key)                # noise and delay as measured
    return (state, s), reading


_, y = jax.jit(lambda c, k: jax.lax.scan(cycle, c, k))((sim.init(arm, home), ft.init(sensor)), jax.random.split(jax.random.PRNGKey(0), 1000))
y = np.asarray(y)[500:]
print('force, N:   ', y[:, :3].mean(0).round(2), ' noise', y[:, :3].std(0).round(3))
print('torque, N m:', y[:, 3:6].mean(0).round(3))
print('weight from the sensor: %.2f kg (the tool is 0.80)' % (np.linalg.norm(y[:, :3].mean(0)) / 9.81))
