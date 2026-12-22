"""The mounting hardware is part of a figure and never part of its dynamics."""
import mujoco
import numpy as np
import pytest
from PIL import Image

from wam_sim import HOME, view


@pytest.mark.parametrize('mount,depth', [('none', 0), ('disc', .043), ('plate', .028), ('pedestal', .270), ('barrett', .700)])
def test_mount(mount, depth):
    from look import paper

    scene = view.Scene(mount=mount, base_pos=(.25, -.12, 1.0))
    m = scene.m
    assert paper.palette_for(m) == 'iris'
    scene.fit([HOME], width=160)
    assert scene.frame[-1] == pytest.approx(1 - view.mjcf.BASE_BELOW - depth, abs=2e-6)
    new = [g for g, *_ in scene.geoms if m.geom(g).name.startswith('look_')]
    assert bool(new) == (mount != 'none')
    for g in new:
        assert m.geom_bodyid[g] == m.geom_contype[g] == m.geom_conaffinity[g] == 0
    if mount in view.looks.MOUNT_HEIGHT:
        g = m.geom('look_' + mount + '_plinth').id
        points = next(p for i, _, _, p in scene.geoms if i == g)
        vertices = points @ scene.d.geom_xmat[g].reshape(3, 3).T + scene.d.geom_xpos[g]
        assert vertices[:, 2].max() == pytest.approx(1 - view.mjcf.BASE_BELOW, abs=2e-6)
        if mount == 'barrett':
            np.testing.assert_allclose(np.ptp(vertices[:, :2], axis=0), [.607, .694], atol=.0005)
            assert (vertices[:, 1].min() + vertices[:, 1].max()) / 2 == pytest.approx(-.12, abs=.001)


def test_mount_switch_and_motion():
    q = np.asarray(HOME)
    assert np.array_equal(view.figure(None, q, width=160, samples=1),
                          view.figure(None, q, width=160, samples=1, mount='disc'))
    assert np.array_equal(view.figure(None, q, width=160, samples=1, mount=False),
                          view.figure(None, q, width=160, samples=1, mount='none'))
    with pytest.raises(ValueError, match='mount'):
        view.Scene(mount='missing')
    states = []
    for mount in view.looks.MOUNTS:
        scene = view.Scene('wam4', mount=mount)
        scene.pose(q[:4])
        for t in range(40):
            scene.d.ctrl[:] = np.sin(t + np.arange(scene.m.nu))
            mujoco.mj_step(scene.m, scene.d)
        states.append(np.r_[scene.d.qpos, scene.d.qvel])
    for state in states[1:]:
        np.testing.assert_array_equal(state, states[0])


def test_mount_cli(tmp_path):
    src, dst = tmp_path / 'arm.npy', tmp_path / 'arm.png'
    np.save(src, np.array([HOME]))
    view.main([str(src), str(dst), '--arm', 'wam7', '--mount', 'barrett', '--mount-color', '#4B5665',
               '--width', '160', '--transparent'])
    with Image.open(dst) as img:
        alpha = np.array(img)[:, :, 3]
        assert alpha[0].max() == alpha[-1].max() == 0
        assert alpha[:, 0].max() == alpha[:, -1].max() == 0
        assert alpha[-len(alpha) // 4:].max() == 255


def test_stand_finish_is_independent():
    from look import palettes

    def finish(palette, color=None):
        scene = view.Scene(palette=palette, mount='barrett', mount_color=color)
        materials = palettes.mount_colors(scene.m)
        for g, _, k, _ in scene.geoms:
            if scene.m.geom(g).name in materials:
                np.testing.assert_allclose(scene.colors[k], materials[scene.m.geom(g).name])
        return np.array([materials['look_barrett_' + part] for part in ('plinth', 'fittings', 'base')])

    metal, fittings, feet = original = finish('iris')
    np.testing.assert_array_equal(original, finish('saffron'))
    assert np.ptp(metal) < 16 and (metal > fittings).all() and (fittings > feet).all()
    tinted = finish('iris', '#4B5665')
    np.testing.assert_allclose(tinted[0], [75, 86, 101], atol=.002)
    np.testing.assert_array_equal(tinted[2], feet)
    assert (tinted[1] < tinted[0]).all()


def test_mount_color_changes_only_the_support():
    kw = dict(width=160, height=272, samples=1, mount='barrett', palette='mint')
    a = view.figure(None, HOME, **kw)
    b = view.figure(None, HOME, mount_color='navy', **kw)
    np.testing.assert_array_equal(a[:130], b[:130])
    assert (a[170:] != b[170:]).sum() > 500
    with pytest.raises(ValueError, match='mount_color'):
        view.Scene(mount='plate', mount_color=(2, 0, 0))
