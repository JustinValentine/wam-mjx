"""Links 1-4 and the motor rotors for the simulator, in real units: a
physically consistent completion of the fit.

The fit is in commanded units and only its 22 base parameters (beta = K delta)
are identified; the rest of the 40 standard parameters is what its prior and
eps-bound left, and its link 4 carries the wrist and the tool at the
identification pose (q5 = q6 = q7 = 0). The simulator needs real units and a
link 4 WITHOUT the wrist and the tool, which move. With the per-joint torque
unit k (commanded = k * real) this solves

    min  || diag(k) tau_real(delta, Ia) - tau_fit ||^2 / N           over random states
         + lam * sum_i D_logdet(J_i, J_i^catalogue)                  (picks one of the many exact fits)
    s.t. delta_4 = rest_4 + wrist and tool at q5..7 = 0
         J(delta_1..3) >= eps I,  J(rest_4) >= eps I,  Ia >= 0

where tau = W(q, dq, ddq) K delta + TM^T diag(Ia) TM ddq (links and rotors).
The residual says how well real-unit physics with these k can carry the fit:
zero (to the solver's precision) means exactly.
"""
import functools
import hashlib
import json
import os
import sys

import numpy as np

from .arm import Arm, ROOT, RANGES, dh, spatial

K_RB_FILE = os.path.join(ROOT, 'ident', 'cable_ident', 'K_rb.npy')     # (22, 40) base parameters of links 1-4


def to_delta(m, c, Ic):
    L = Ic + m * (c @ c * np.eye(3) - np.outer(c, c))
    return np.array([L[0, 0], L[0, 1], L[0, 2], L[1, 1], L[1, 2], L[2, 2], *(m * c), m])


def from_delta(d):
    Lxx, Lxy, Lxz, Lyy, Lyz, Lzz, lx, ly, lz, m = d
    L = np.array([[Lxx, Lxy, Lxz], [Lxy, Lyy, Lyz], [Lxz, Lyz, Lzz]])
    c = np.array([lx, ly, lz]) / m
    return dict(m=m, c=c, I=L - m * (c @ c * np.eye(3) - np.outer(c, c)))


def pseudo(d):
    Lxx, Lxy, Lxz, Lyy, Lyz, Lzz, lx, ly, lz, m = [d[i] for i in range(10)]
    h = 0.5 * (Lxx + Lyy + Lzz)
    rows = [[h - Lxx, -Lxy, -Lxz, lx], [-Lxy, h - Lyy, -Lyz, ly], [-Lxz, -Lyz, h - Lzz, lz], [lx, ly, lz, m]]
    if isinstance(d, np.ndarray):
        return np.array(rows, float)
    import cvxpy as cp
    return cp.bmat(rows)


def distal(arm, tool):
    """The wrist (catalogue) and the tool at q5..7 = 0, as a delta in DH frame 4."""
    out = np.zeros(10)
    T, bodies = np.eye(4), []
    for j in range(4, arm.dof):
        T = T @ dh(arm.alpha[j], arm.a[j], arm.d[j])
        bodies.append((arm.catalogue[j], T))
    bodies.append((tool, T @ dh(0.0, 0.0, arm.toolplate)))
    for b, T in bodies:
        m, h, L = spatial(b['m'], b['c'], b['I'], T)
        out += np.array([L[0, 0], L[0, 1], L[0, 2], L[1, 1], L[1, 2], L[2, 2], *h, m])
    return out


def states(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    q = rng.uniform(RANGES[:4, 0], RANGES[:4, 1], (n, 4))
    return q, rng.normal(0, 1.0, (n, 4)), rng.normal(0, 5.0, (n, 4))


def fit_torque(arm, q, dq, ddq):
    """The fit's links and rotors, commanded units (n, 4)."""
    from . import regressor
    beta = np.array(arm.fit['theta'][:22])
    tau = regressor.W_rb(q, dq, ddq) @ beta
    return tau + (ddq @ arm.TM.T * arm.rotor) @ arm.TM


def _key(arm, unit, lam, eps, rotor):
    """Everything the solution depends on, so that a stored one is never used for another fit."""
    v = [arm.fit['theta'], arm.rotor.tolist(), [float(u) for u in unit], lam, eps, None if rotor is None else [float(x) for x in rotor],
         arm.tool['m'], arm.tool['c'].tolist(), [[b['m'], b['c'].tolist(), b['I'].tolist()] for b in arm.catalogue]]
    return hashlib.sha1(json.dumps(v).encode()).hexdigest()


def _store(arm):
    return os.path.join(arm.dir, 'links.json')


@functools.lru_cache(maxsize=16)
def complete(name, unit, lam=1e-4, eps=1e-5, rotor=None):
    """rotor: fixed motor 1-4 rotor inertias (kg m^2, real) instead of solving for them. Solutions kept in the
    arm's links.json (python -m wam_sim.complete NAME writes them) do not need cvxpy."""
    arm = Arm(name)
    if os.path.exists(_store(arm)):
        v = json.load(open(_store(arm))).get(_key(arm, unit, lam, eps, rotor))
        if v:
            return dict(v, links=[dict(m=b['m'], c=np.array(b['c']), I=np.array(b['I'])) for b in v['links']],
                        rotor=np.array(v['rotor']), rms=np.array(v['rms']), fit_rms=np.array(v['fit_rms']))
    return solve(arm, unit, lam, eps, rotor)


def solve(arm, unit, lam=1e-4, eps=1e-5, rotor=None):
    try:
        import cvxpy as cp
    except ImportError:
        raise ImportError('arms/%s has no stored links for these settings; solving for them needs '
                          'pip install "wam-mjx[fit]"' % arm.name) from None
    from . import regressor
    K_RB = np.load(K_RB_FILE)
    from .mjcf import tool_body
    k = np.asarray(unit, float)[:4]
    dist = distal(arm, tool_body(arm))
    q, dq, ddq = states()
    y = fit_torque(arm, q, dq, ddq)                                 # (n, 4) commanded
    Wd = regressor.W_rb(q, dq, ddq) @ K_RB                            # (n, 4, 40): tau = Wd delta
    # rotor columns: tau_j = sum_m TM[m, j] Ia_m (TM ddq)_m
    xdd = ddq @ arm.TM.T                                              # (n, 4 motors)
    Rot = np.einsum('mj,nm->njm', arm.TM, xdd)                        # (n, 4 joints, 4 motors)
    A = np.concatenate([Wd, Rot], axis=2) * k[None, :, None]          # commanded = k * real
    b = y - k[None, :] * (Wd @ np.concatenate([np.zeros(30), dist]))
    A, b = A.reshape(-1, 44), b.reshape(-1)
    Q, Rr = np.linalg.qr(A)
    c = Q.T @ b
    x = cp.Variable(44)
    rest, Ia = x[:40], x[40:]
    obj = cp.sum_squares(Rr @ x - c) / len(q)
    cons = [Ia >= 0] if rotor is None else [Ia == np.asarray(rotor, float)]
    prior = [to_delta(bb['m'], bb['c'], bb['I']) for bb in arm.catalogue[:4]]
    for i in range(4):
        J = pseudo(rest[10 * i:10 * i + 10])
        cons.append(J >> eps * np.eye(4))
        J0 = pseudo(prior[i])
        e, V = np.linalg.eigh(J0)
        J0 = V @ np.diag(np.maximum(e, 1e-4)) @ V.T
        obj = obj + lam * (-cp.log_det(J) + cp.trace(np.linalg.inv(J0) @ J))
    prob = cp.Problem(cp.Minimize(obj), cons)
    prob.solve(solver='CLARABEL')
    if prob.status not in ('optimal', 'optimal_inaccurate'):
        raise RuntimeError('completion: %s' % prob.status)
    r, ia = x.value[:40], np.maximum(x.value[40:], 0.0)
    full = np.concatenate([r[:30], r[30:] + dist])
    tau_real = Wd @ full + np.einsum('njm,m->nj', Rot, ia)
    res = k[None, :] * tau_real - y
    return dict(links=[from_delta(r[10 * i:10 * i + 10]) for i in range(4)], rotor=ia,
                rms=np.sqrt((res ** 2).mean(0)), fit_rms=np.sqrt((y ** 2).mean(0)),
                min_eig=[float(np.linalg.eigvalsh(pseudo(r[10 * i:10 * i + 10])).min()) for i in range(4)],
                status=prob.status)


def main():
    """Solve for the models Sim builds (rigid, elastic, fitted drive) and keep them in arms/NAME/links.json."""
    arm = Arm(sys.argv[1] if len(sys.argv) > 1 else 'slax')
    unit, out = (float(arm.unit),) * 4, {}
    for rot in {None, arm.motor_rotor, arm.drive['motor_rotor'] if arm.drive else None}:
        rotor = None if rot is None else (float(rot),) * 4
        v = solve(arm, unit, rotor=rotor)
        out[_key(arm, unit, 1e-4, 1e-5, rotor)] = dict(
            links=[dict(m=float(b['m']), c=b['c'].tolist(), I=b['I'].tolist()) for b in v['links']], rotor=np.asarray(v['rotor']).tolist(),
            rms=v['rms'].tolist(), fit_rms=v['fit_rms'].tolist(), min_eig=v['min_eig'], status=v['status'])
    json.dump(out, open(_store(arm), 'w'), indent=1)
    print('wrote', _store(arm), len(out), 'models')


if __name__ == '__main__':
    main()
