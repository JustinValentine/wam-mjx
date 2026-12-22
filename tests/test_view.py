"""Figures: what is drawn, in which colour, and from what kind of input. Small and coarse, to be quick."""
import mujoco
import numpy as np
import pytest

from wam_sim import HOME, view

QUICK = dict(width=160, samples=1)
Q = np.array(HOME)
SWING = Q + np.linspace(0, 1, 40)[:, None] * np.array([0.9, 0, 0, 0, 0, 0, 0])
CUBE = '<body name="cube" pos=".8 0 1.6"><freejoint/><geom type="box" size=".06 .06 .06" mass="1" rgba="1 0 0 1"/></body>'


def red(img):
    x = img[..., :3].astype(int)
    return (x[..., 0] > 90) & (x[..., 1] < 60) & (x[..., 2] < 60)


@pytest.mark.parametrize('arm', ['slax', 'wam7', 'wam4'])
def test_arms(arm):
    n = 4 if arm == 'wam4' else 7
    img = view.figure(None, SWING[:, :n], arm, **QUICK)
    assert img.shape[1] == 160 and img.shape[2] == 4 and (img[..., 3] == 255).all()
    ink = (img[..., :3] < 250).any(2)
    assert 0.1 < ink.mean() < 0.9
    assert not ink[0].any() and not ink[-1].any() and not ink[:, 0].any() and not ink[:, -1].any()      # nothing cut off


def test_transparent_and_shadow():
    a = view.figure(None, Q, background=None, **QUICK)
    b = view.figure(None, Q, background=None, shadow=True, **QUICK)
    assert (a[..., 3] == 0).mean() > 0.3 and (a[..., 3] == 255).mean() > 0.1
    soft = (b[..., 3] > 5) & (b[..., 3] < 200) & (b[..., :3] < 5).all(2)
    assert soft.sum() > 50                                        # a shadow: black, partly opaque


def test_palettes():
    assert np.allclose(view.palette_colors('#0072B2')[0], [0, 114, 178])
    c = view.palette_colors(dict(shell='white', wrist='black'))
    assert np.allclose(c[0], 255) and np.allclose(c[2], 0)
    for bad in ('irs', dict(hull='red')):
        with pytest.raises(ValueError):
            view.palette_colors(bad)
    for p in view.PALETTES.values():
        assert len(p) == len(view.PARTS)


def test_objects_move_and_fade():
    cube = np.tile([0.8, 0, 1.6, 1, 0, 0, 0], (40, 1))
    cube[:, 1] = np.linspace(-0.4, 0.4, 40)
    log = dict(q_true=np.tile(Q, (40, 1)), objects=cube)
    one = view.figure(None, log, 'slax', objects=CUBE, poses=1, **QUICK)
    two = view.figure(None, log, 'slax', objects=CUBE, poses=2, **QUICK)
    assert red(one).sum() > 20
    x = two[..., :3].astype(int)
    pale = (x[..., 0] - x[..., 1] > 15) & (x[..., 0] > 200) & (x[..., 1] > 120) & (abs(x[..., 1] - x[..., 2]) < 12)
    assert pale.sum() > 20 and red(two).sum() > 20                # the first place faint, the last in full


def test_ghost_shows_in_front_of_what_stands_still():
    """A faded arm in front of a wall must not disappear behind the wall of the last pose."""
    wall = '<geom type="box" size=".02 1 .6" pos="-.6 0 1.6" rgba="1 0 0 1"/>'
    s = view.Scene(objects=wall, view='front').fit(SWING[[0, 39]], width=160)
    both, last = (s.draw(SWING[39], ghosts, samples=1).astype(int) for ghosts in ([SWING[0]], []))
    assert red(last).sum() > 1000                                 # the wall fills most of the picture
    assert (red(last) & (np.abs(both - last).max(2) > 12)).sum() > 50      # and the faded arm shows on it


def test_own_scene():
    spec = mujoco.MjSpec.from_string('<mujoco><worldbody><geom type="plane" size="0 0 1"/><geom type="capsule" size=".05 .3"'
                                     ' pos=".5 0 1" rgba="1 0 0 1"/><frame name="mount"/></worldbody></mujoco>')
    child = mujoco.MjSpec.from_file(view.mjcf.MESHES + '/../wam4/wam4.xml')
    spec.attach(child, prefix='wam/', frame=spec.frame('mount'))
    m = spec.compile()
    img = view.figure(None, Q[:4], m, palette='#0000FF', **QUICK)
    x = img[..., :3].astype(int)
    assert red(img).sum() > 20 and ((x[..., 2] > 90) & (x[..., 0] < 60)).sum() > 100     # their object, our arm in blue


def test_logs(tmp_path):
    t = np.arange(40) * 0.01
    np.savetxt(tmp_path / 'a.csv', np.column_stack([t + 5, SWING]), delimiter=',', header='time,' + ','.join('q%d' % k for k in range(1, 8)), comments='')
    np.savetxt(tmp_path / 'b.dat', np.column_stack([t, SWING, SWING * 0, SWING * 0, np.zeros((40, 10))]))
    np.savez(tmp_path / 'c.npz', q=SWING, t=t)
    for f in ('a.csv', 'b.dat', 'c.npz'):
        when, q = view.load(str(tmp_path / f))
        assert np.allclose(q, SWING) and np.allclose(when, t), f
    np.savetxt(tmp_path / 'd.txt', np.zeros((3, 6)))
    with pytest.raises(ValueError, match='6 columns and no header'):
        view.load(str(tmp_path / 'd.txt'))
    view.main([str(tmp_path / 'a.csv'), str(tmp_path / 'a.png'), '--from', '0.1', '--width', '160', '--transparent'])
    view.main([str(tmp_path / 'a.csv'), str(tmp_path / 'a.gif'), '--width', '160'])
    assert (tmp_path / 'a.png').stat().st_size > 1000 and (tmp_path / 'a.gif').stat().st_size > 1000


def test_mistakes():
    for q, kw in ((np.zeros((2, 5, 7)), {}), (np.zeros((5, 3)), {}), (SWING, dict(path='nose')), (Q, dict(view='up'))):
        with pytest.raises(ValueError):
            view.figure(None, q, **kw, **QUICK)


def test_gif_keeps_the_colour_of_a_moving_goal(tmp_path):
    """A GIF has 256 colours; a small goal must not lose its own, and must move with the rows of q."""
    from PIL import Image, ImageSequence
    file = str(tmp_path / 'goal.gif')
    q = np.tile(view.HOME, (20, 1))
    goal = np.linspace([0.6, 0.5, 1.9], [0.6, -0.5, 1.9], 20)
    view.video(file, q, 'wam7', hz=20, points={'#2A9D5B': goal}, width=240, samples=2)
    frames = [np.asarray(f.convert('RGB')).astype(int) for f in ImageSequence.Iterator(Image.open(file))]
    green = [np.argwhere(f[..., 1] - np.maximum(f[..., 0], f[..., 2]) > 25) for f in (frames[0], frames[-1])]
    assert len(green[0]) > 10 and len(green[1]) > 10
    assert (frames[-1][0, 0] == 255).all()                 # the white background stays white
    assert np.abs(green[0].mean(0) - green[1].mean(0)).max() > 20
