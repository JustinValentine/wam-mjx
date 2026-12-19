"""A Robotiq 2F-140 gripper on the tool, for pictures.

    from look import gripper
    xml = mjcf.build(meshes=True, **gripper.robotiq_2f140())

The parts are visual only: they sit in the tool body as geoms without contact, and the tool keeps
its calibrated mass, so the arm moves exactly as it does without them. The meshes and the part
placements are Robotiq's (models/meshes/robotiq_2f140, from the ROS-Industrial robotiq package,
BSD licence). `python -m look.gripper` rebuilds the cleaned meshes the renderers use.

The force sensor and the adapter under the gripper are drawn as the tool's plain disc.
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MESHES = HERE.parent / 'models' / 'meshes' / 'robotiq_2f140'
SENSOR_H = 0.026      # m, force sensor and adapter plate under the coupling (drawn as the tool's disc)
COUPLING_H = 0.0139   # m
CREASE = 35.0         # deg, edges sharper than this stay sharp

# geom name -> the look's surface (look/style.py SURFACES)
SURFACE = {'gripper_coupling': 'wrist', 'gripper_base': 'base'}
for _s in ('left', 'right'):
    SURFACE.update({'gripper_%s_outer_knuckle' % _s: 'joint', 'gripper_%s_outer_finger' % _s: 'tool',
                    'gripper_%s_inner_knuckle' % _s: 'tool', 'gripper_%s_inner_finger' % _s: 'tool',
                    'gripper_%s_pad' % _s: 'wrist'})
MESH = {'coupling': 'robotiq_arg2f_coupling', 'base': 'robotiq_arg2f_base_link',
        'outer_knuckle': 'robotiq_arg2f_140_outer_knuckle', 'outer_finger': 'robotiq_arg2f_140_outer_finger',
        'inner_knuckle': 'robotiq_arg2f_140_inner_knuckle', 'inner_finger': 'robotiq_arg2f_140_inner_finger'}
PAD = (0.027, 0.065, 0.0075)    # m, the finger pad (a box)


def _rot(axis, angle):
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    c, s = np.cos(angle), np.sin(angle)
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


def _frame(xyz=(0, 0, 0), rpy=(0, 0, 0), axis=None, angle=0.0):
    """A URDF joint: origin (fixed-axis roll, pitch, yaw), then a turn about its axis."""
    T = np.eye(4)
    T[:3, :3] = _rot((0, 0, 1), rpy[2]) @ _rot((0, 1, 0), rpy[1]) @ _rot((1, 0, 0), rpy[0])
    T[:3, 3] = xyz
    if axis is not None:
        T[:3, :3] = T[:3, :3] @ _rot(axis, angle)
    return T


def parts(closing=0.0):
    """(name, mesh key or None for the pad, 4x4 pose in the gripper's base frame) of every part.
    closing: the finger joint, 0 (open, 140 mm) to 0.7 rad (closed)."""
    r = np.pi / 2 + 0.725
    out = [('base', 'base', np.eye(4))]
    for side, reflect in (('left', 1.0), ('right', -1.0)):
        yaw = 0.0 if reflect > 0 else np.pi
        knuckle = _frame((0, -reflect * 0.030601, 0.054905), (r, 0, yaw), (-1, 0, 0), closing)
        finger = knuckle @ _frame((0, 0.01821998610742, 0.0260018192872234))
        inner = finger @ _frame((0, 0.0817554015893473, -0.0282203446692936), (-0.725, 0, 0), (1, 0, 0), closing)
        pad = inner @ _frame((0, 0.0457554015893473, -0.0272203446692936))
        link = _frame((0, -reflect * 0.0127, 0.06142), (r, 0, (reflect - 1) * np.pi / 2), (1, 0, 0), -closing)
        out += [(side + '_outer_knuckle', 'outer_knuckle', knuckle), (side + '_outer_finger', 'outer_finger', finger),
                (side + '_inner_finger', 'inner_finger', inner), (side + '_pad', None, pad),
                (side + '_inner_knuckle', 'inner_knuckle', link)]
    return out


def _quat(R):
    w = np.sqrt(max(0.0, 1 + np.trace(R))) / 2
    if w > 1e-6:
        return np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(max(0.0, 1 + R[i, i] - R[j, j] - R[k, k])) * 2
    q = np.zeros(4)
    q[0], q[1 + i], q[1 + j], q[1 + k] = (R[k, j] - R[j, k]) / s, s / 4, (R[j, i] + R[i, j]) / s, (R[k, i] + R[i, k]) / s
    return q


def robotiq_2f140(closing=0.0, turn=0.0, clean=True):
    """Keyword arguments for wam_sim.mjcf.build that put the gripper on the tool.
    closing: 0 (open) to 0.7 rad; turn: the gripper turned about the tool's axis (rad; at 0 the
    fingers open along the tool frame's y). clean: use the cleaned meshes (else Robotiq's STLs)."""
    from wam_sim import mjcf
    from wam_sim.arm import Arm

    def f(a):
        return ' '.join('%.9g' % x for x in a)

    assets, geoms = [], []
    for key, stem in MESH.items():
        scale = ' scale=".001 .001 .001"' if key == 'coupling' and not clean else ''
        path = MESHES / 'clean' / (stem + '.obj') if clean else MESHES / (stem + '.stl')
        assets.append('<mesh name="gripper_%s" file="%s"%s/>' % (key, path, scale))
    vis = 'contype="0" conaffinity="0" group="1" mass="0" rgba=".2 .2 .22 1"'
    mount = _frame((0, 0, SENSOR_H), (0, 0, turn))
    place = mount @ _frame((0, 0, COUPLING_H / 2 + 0.00005))
    geoms.append('<geom name="gripper_coupling" type="mesh" mesh="gripper_coupling" pos="%s" quat="%s" %s/>'
                 % (f(place[:3, 3]), f(_quat(place[:3, :3])), vis))
    base = mount @ _frame((0, 0, COUPLING_H))
    for name, key, T in parts(closing):
        T = base @ T
        shape = 'type="mesh" mesh="gripper_%s"' % key if key else 'type="box" size="%s"' % f(np.array(PAD) / 2)
        geoms.append('<geom name="gripper_%s" %s pos="%s" quat="%s" %s/>' % (name, shape, f(T[:3, 3]), f(_quat(T[:3, :3])), vis))
    tool = dict(mjcf.tool_body(Arm('slax')), h=SENSOR_H)
    return dict(extra_assets='\n'.join(assets), tool_extra='\n'.join(geoms), tool=tool)


# ---- the cleaned meshes: welded, in metres, with normals that keep the sharp edges

def _read_stl(path):
    dtype = np.dtype([('normal', '<f4', 3), ('p', '<f4', (3, 3)), ('attr', '<u2')])
    return np.fromfile(path, dtype=dtype, offset=84)['p'].astype(float)


def clean_mesh(path, out, scale=1.0, tol=1e-6):
    """Weld the STL's corners (tol, m) and give every corner the angle-weighted mean of the face
    normals around its vertex that lie within CREASE of its own face's."""
    tri = _read_stl(path) * scale
    key = np.round(tri.reshape(-1, 3) / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    v, faces = tri.reshape(-1, 3)[first], inv.reshape(-1, 3)
    p = v[faces]
    a, b = np.roll(p, -1, axis=1) - p, np.roll(p, 1, axis=1) - p
    cross = np.cross(a, b)
    area = np.linalg.norm(cross, axis=2)
    keep = area[:, 0] > 0
    faces, cross, area, a, b = faces[keep], cross[keep], area[keep], a[keep], b[keep]
    unit = cross[:, 0] / area[:, :1]
    angle = np.arctan2(area, (a * b).sum(axis=2))
    corners = [[] for _ in range(len(v))]
    for i, face in enumerate(faces):
        for c in range(3):
            corners[face[c]].append((i, angle[i, c]))
    limit = np.cos(np.deg2rad(CREASE))
    normals = np.zeros((len(faces), 3, 3))
    for i, face in enumerate(faces):
        for c in range(3):
            around = corners[face[c]]
            ids = np.array([k for k, _ in around])
            w = np.array([x for _, x in around])
            near = unit[ids] @ unit[i] > limit
            n = (unit[ids[near]] * w[near, None]).sum(0)
            normals[i, c] = n / np.linalg.norm(n)
    n, idx = np.unique(np.round(normals.reshape(-1, 3), 7), axis=0, return_inverse=True)
    out.parent.mkdir(exist_ok=True)
    with out.open('w') as file:
        file.write('# Robotiq 2F-140, metres. Derived from %s, see ../LICENSE\n' % path.name)
        np.savetxt(file, v, fmt='v %.9g %.9g %.9g')
        np.savetxt(file, n, fmt='vn %.7g %.7g %.7g')
        np.savetxt(file, np.stack([faces + 1, idx.reshape(-1, 3) + 1], axis=-1).reshape(-1, 6), fmt='f %d//%d %d//%d %d//%d')
    print('%-36s %6d faces, %6d vertices' % (path.name, len(faces), len(v)))


if __name__ == '__main__':
    for key, stem in MESH.items():
        clean_mesh(MESHES / (stem + '.stl'), MESHES / 'clean' / (stem + '.obj'), 0.001 if key == 'coupling' else 1.0)
