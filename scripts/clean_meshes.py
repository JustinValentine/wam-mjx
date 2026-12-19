"""Rebuild the visual meshes from the supplied Barrett binary STLs, in metres."""
from pathlib import Path
import hashlib

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
MESHES = ROOT / ('models' if (ROOT / 'models/meshes').is_dir() else 'assets') / 'meshes'
TOL = 1e-8  # 10 nm, smaller than the shortest intentional edge in these files


def groups(n, pairs):
    edges = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(n, n))
    return connected_components(edges, directed=False)[1]


def read_stl(path):
    dtype = np.dtype([('normal', '<f4', 3), ('p', '<f4', (3, 3)), ('attr', '<u2')])
    raw = np.fromfile(path, dtype=dtype, offset=84)['p'].astype(float)
    assert len(raw) == int.from_bytes(path.read_bytes()[80:84], 'little')
    v, f = np.unique(raw.reshape(-1, 3), axis=0, return_inverse=True)
    f = f.reshape(-1, 3)
    return v, f


def weld(v, f):
    pairs = cKDTree(v).query_pairs(TOL, output_type='ndarray')
    mapping = groups(len(v), pairs)
    clean = np.zeros((mapping.max() + 1, 3))
    np.add.at(clean, mapping, v)
    clean /= np.bincount(mapping)[:, None]
    error = np.max(np.linalg.norm(clean[mapping] - v, axis=1))
    assert error <= TOL
    return clean, mapping[f], error


def adjacency(f):
    # Sort the edge endpoints while retaining the two corresponding corner IDs.
    ids = np.arange(f.size).reshape(f.shape)
    pairs = np.stack([ids, np.roll(ids, -1, axis=1)], axis=-1).reshape(-1, 2)
    edge = f.ravel()[pairs]
    reverse = edge[:, 0] > edge[:, 1]
    pairs[reverse] = pairs[reverse, ::-1]
    edge = f.ravel()[pairs]
    order = np.lexsort((edge[:, 1], edge[:, 0]))
    a, b = order[::2], order[1::2]
    assert np.array_equal(edge[a], edge[b]) and (reverse[a] != reverse[b]).all()
    assert not np.all(edge[a][1:] == edge[a][:-1], axis=1).any()
    return pairs[a], pairs[b]


def normals(v, f, crease=35):
    # Angle weighting keeps long, thin triangles from biasing the normals of
    # cylinders. Split only the corner normals at creases, never the vertex.
    p = v[f]
    a = np.roll(p, -1, axis=1) - p
    b = np.roll(p, 1, axis=1) - p
    cross = np.cross(a, b)
    area = np.linalg.norm(cross, axis=2)
    assert (area > 0).all()
    unit = cross[:, 0] / area[:, :1]
    left, right = adjacency(f)
    i, j = left[:, 0] // 3, right[:, 0] // 3
    smooth = (unit[i] * unit[j]).sum(axis=1) > np.cos(np.deg2rad(crease))
    links = np.column_stack([left[smooth].ravel(), right[smooth].ravel()])
    index = groups(f.size, links)
    angle = np.arctan2(area, (a*b).sum(axis=2))
    n = np.zeros((index.max() + 1, 3))
    np.add.at(n, index, (unit[:, None] * angle[:, :, None]).reshape(-1, 3))
    n /= np.linalg.norm(n, axis=1)[:, None]
    assert np.isfinite(n).all()
    return n, index.reshape(f.shape)


def convert(path, out):
    src, faces = read_stl(path)
    v, f, error = weld(src, faces)
    if path.name == 'wrist_yaw_link_fine.stl':
        # Two opposite triangulations of the same flat quad over a tiny groove.
        # Identify by connectivity; never remove a nearby or unrelated face.
        ids = np.unique(f[:4])
        assert len(ids) == 4 and np.all(np.bincount(f[:4].ravel())[ids] == 3)
        assert np.linalg.matrix_rank(v[ids] - v[ids[0]]) == 2
        assert np.linalg.norm(np.ptp(v[ids], axis=0)) < .004
        f = f[4:]
    n, idx = normals(v, f)
    assert len(np.unique(f)) == len(v)
    assert np.allclose([v.min(0), v.max(0)], [src.min(0), src.max(0)], atol=TOL, rtol=0)
    with (out / (path.stem + '.obj')).open('w') as file:
        file.write(f'# Barrett WAM, metres. Derived from {path.name}, see ../COPYING\n')
        file.write('# Source SHA-256 ' + hashlib.sha256(path.read_bytes()).hexdigest() + '\n')
        np.savetxt(file, v, fmt='v %.12g %.12g %.12g')
        np.savetxt(file, n, fmt='vn %.9g %.9g %.9g')
        np.savetxt(file, np.stack([f+1, idx+1], axis=-1).reshape(-1, 6),
                   fmt='f %d//%d %d//%d %d//%d')
    print(f'{path.stem:26s} {len(src)-len(v):3} welded  {len(f):5} faces  {error*1e9:.6g} nm max')


if __name__ == '__main__':
    output = MESHES / 'clean'
    output.mkdir(exist_ok=True)
    for source in sorted(MESHES.glob('*_fine.stl')):
        convert(source, output)
