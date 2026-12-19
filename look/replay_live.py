"""Moving-camera 60 fps replay using the same Iris renderer as the fixed camera."""
import argparse
from math import cos, sin, pi, radians, tan

import numpy as np

from look import replay


def camera(t):
    # Project the orbit's look-at point onto the orthographic screen axes.
    u = np.clip((t-2.7)/4, 0., 1.)
    blend = u**3*(10 - 15*u + 6*u*u)
    orbit = .5-.5*cos(pi*t/18)
    az, el = 75-47*orbit, radians(21+6*orbit)
    a = radians(az)
    dx = .27*sin(a)-.01*cos(a)
    dy = (.27*cos(a)+.01*sin(a))*sin(el)+(1.15-.09*blend)*cos(el)
    return az, tan(el), dx, dy, 1.56


def movie(path, preview=False):
    return replay.movie(path, fps=60, camera=camera, width=1920, preview=preview)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log')
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    movie(args.log, args.preview)
