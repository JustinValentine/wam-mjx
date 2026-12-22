"""A Barrett WAM in MuJoCo/MJX: from wam_sim import Sim, HOME."""
HOME = (0.0, 0.3, 0.0, 1.8, 0.0, 0.5, 0.0)       # rad: elbow up, hand in front of the arm (+x)


def __getattr__(name):                            # JAX is only loaded when the simulator is
    if name == 'Sim':
        from .sim import Sim
        return Sim
    raise AttributeError('module wam_sim has no attribute %r' % name)
