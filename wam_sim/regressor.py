"""The controller's J1-J4 regressor (native/regressor_W.h, as on the robot), through ctypes."""
import ctypes
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NATIVE = os.path.join(HERE, 'native')
_SO = os.path.join(NATIVE, '_regressor.so')
FC_COLS = [2, 11, 20, 29]
FV_COLS = [1, 10, 19, 28]
RB_COLS = [c for c in range(30) if c not in FC_COLS + FV_COLS]
EIGEN = next((d for d in ('/opt/homebrew/include', '/usr/include', '/usr/local/include')    # holds eigen3/Eigen
              if os.path.isdir(os.path.join(d, 'eigen3', 'Eigen'))), '/opt/homebrew/include')


def _lib():
    h = os.path.join(NATIVE, 'regressor_W.h')
    if not os.path.exists(_SO) or os.path.getmtime(_SO) < os.path.getmtime(h):
        src = os.path.join(NATIVE, '_regressor.cpp')
        with open(src, 'w') as f:
            f.write('#include "regressor_W.h"\n'
                    'extern "C" void batch_W(int n, const double* q, const double* dq, const double* ddq, double* W) {\n'
                    '  for (int k = 0; k < n; ++k) calculate_W(q + 4*k, dq + 4*k, ddq + 4*k, W + 120*k);\n}\n')
        subprocess.check_call(['c++', '-O2', '-std=c++14', '-shared', '-fPIC', '-I' + EIGEN, '-o', _SO, src])
    return ctypes.CDLL(_SO)


_L = None


def W30(q, dq, ddq):
    global _L
    if _L is None:
        _L = _lib()
    q, dq, ddq = (np.ascontiguousarray(np.atleast_2d(x), dtype=np.float64) for x in (q, dq, ddq))
    out = np.zeros((q.shape[0], 4, 30))
    P = ctypes.POINTER(ctypes.c_double)
    _L.batch_W(q.shape[0], q.ctypes.data_as(P), dq.ctypes.data_as(P), ddq.ctypes.data_as(P), out.ctypes.data_as(P))
    return out


def W_rb(q, dq, ddq):
    return W30(q, dq, ddq)[:, :, RB_COLS]
