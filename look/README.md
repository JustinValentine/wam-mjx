# WAM figures

The default Iris scene uses violet links, lilac joints and a gold wrist accent. The thin mounting plate is centred on the first joint and has no collision geometry. Select `--style slate` for the earlier teal version.

## Choosing a palette

Use `palette='factory'` for medium grey shoulder covers, aluminium links, a silver base and darker hardware at the elbow and wrist. The palette is based on [Barrett’s WAM photos](https://barrett.com/wam/) and [home-position photo](https://web.barrett.com/support/WAM_Documentation/HomePosition.jpg), with darker covers for contrast. Iris remains the default.

<img src="../media/factory.png" width="880" alt="Factory colours on the bare 4-DOF WAM, the 7-DOF WAM on a slim plate and SLAX on a Barrett stand">

```python
from wam_sim.view import figure

figure('wam.png', [0.1, 0.43, 0.04, 1.76, -0.38, 0.44, 0], arm='wam7',
       palette='factory', mount='plate', view=(125, -17))
```

For a recording, run `wam picture log.csv wam.png --arm wam7 --palette factory`. In the live viewer, use `--style factory`.

For a single arm on white, try `palette='cobalt'` in `wam_sim.view.figure`. For a plot with several coloured paths, `titanium` keeps the arm neutral. The dark joints on `mint` and `saffron` stand out even in greyscale. For a darker arm with pale joints, try `fern` or `rose`.

The same reach is shown in the other twelve palettes below. Earlier poses fade into the background. The dots show the colours of the links, joints, palm and base, in that order.

<img src="../media/palette-motion.png" width="880" alt="The same reach in iris, cobalt, mint, saffron, rose, fern, titanium, graphite, vermilion, jade, sky and porcelain">

## Choosing a mount

The mounting hardware is visual only. The WAM's own base housing stays on the arm, and its position, mass and contacts stay the same. The original disc remains the default.

<img src="../media/mounts.png" width="880" alt="The bare WAM, a slim plate, the original disc, a short pedestal and the six-leg Barrett stand">

```python
from wam_sim.view import figure
figure('arm.png', log, sim, mount=False, background=None)
figure('reach.png', log, sim, mount='plate', palette='cobalt')
figure('setup.png', log, sim, mount='barrett', shadow=True)
figure('dark-stand.png', log, sim, palette='iris', mount='barrett', mount_color='#4B5665')
```

The Barrett stand defaults to satin aluminium with darker fittings and charcoal feet. Change the metal on any mount with `mount_color`. It accepts a hex code, a colour name or an RGB triple in the range 0–1. The arm keeps its own palette. [Compare stand finishes](../media/stand-finishes.png).

These options work in `strip`, `video` and `show` for a named WAM or a `Sim` built from one. A supplied XML file or `MjModel` keeps its own hardware. On the command line, use `wam picture log.csv arm.png --mount none` or replace `none` with `plate`, `disc`, `pedestal` or `barrett`. Both the command line and the styled viewer accept `--mount-color '#4B5665'` alongside `--mount`.

The [six-leg stand](../media/barrett-stand.png) follows [Barrett's assembly guide](https://web.barrett.com/support/WAM_Documentation/WAM_Stand_Instructions.pdf). The 694 × 607 mm footprint and three 11 mm holes on a 375 mm radius come from the drawing. The 700 mm height, tube dimensions and plate profiles are estimates from the assembly views. Use this model for illustration only.

The feet extend 46 mm below the default simulation floor because the arm stays fixed. To align them with z = 0 in a new scene, use `Sim('slax', build=dict(base_pos=(0, 0, 1.046)))`.

The meshes ship with the package. To regenerate them, run `python scripts/make_mounts.py` with Shapely 2.1 or newer.

## Mesh illustrations

The styled viewer uses cleaned OBJs from the bundled meshes’ `clean/` directory. Run `python scripts/clean_meshes.py` from the project root to rebuild them. The original STLs remain available in `--style plain`. Welding joins seams within 10 nm, and the wrist yaw mesh loses four overlapping triangles. Angle-weighted normals preserve creases at 35 degrees.

Run `python -m look.palettes` to render a 2400 × 1800 orthographic view of the cleaned arm in each shared palette and a labeled comparison under `look/out/palettes/`. The offline renderer uses a C++20 compiler, the mesh corner normals supplied by MuJoCo, ambient occlusion and a soft area light. Use `--preview` for smaller test renders.

For the live viewer run `mjpython scripts/view.py slax --style cobalt` on macOS or `python scripts/view.py slax --style cobalt` on Linux. The viewer and `look.palettes` support all the palettes above except `graphite` and `sky`, which are available through `wam_sim.view`. The live renderer uses its own lighting. Use `--style research` for the earlier blue and orange palette.

## Recorded motion

Run `python -m look.replay /path/to/freedrive_20261207_202755.csv` for the 18-second Iris video. It uses the recorded SLAX joint angles from 332.5 s through 350.5 s, linearly interpolated at 30 frames/s. MuJoCo computes the forward kinematics for each frame. The offline renderer uses the same cleaned meshes, mounting plate, and palette as the paper illustrations. The camera is fixed and orthographic. The input CSV has a comment, a header, then time in seconds and q1 through q7 in radians. No hardware connection is involved.

Run `python -m look.replay_live /path/to/freedrive_20261207_202755.csv` for a second view with a gently moving camera. This uses the same time window, paper renderer, lighting and Iris materials at 1920 × 1080, 60 frames/s. Add `--preview` for a framing check.

## Optional motion example

Run `python -m look.figure` from the project root to generate two 2400 × 1800 PNGs and a six-second clip in `look/out`. Use `iris.png` for the clean view or `trajectory.png` and `trajectory.mp4` for the tool path. These figures place a drawing plane against the bottom of the plate. The interactive scene retains the full space below the arm.

The coloured curve joins 180 forward-kinematic tool-tip positions along a prescribed figure eight. Purple to orange indicates progression through a cycle. Dots mark half-second intervals at 30 frames per second. The example uses inverse kinematics and demonstrates geometry only. It provides no measurements of tracking or controller accuracy.

- `style.restyle(xml, 'cobalt')` takes the MJCF from `mjcf.build` (or a task built on it) and returns it with materials, lights, a backdrop and a mount. Any name in `style.STYLES` works. The floor geom keeps its collision settings but is hidden.
- `render.py`: `Renderer(model, w, h)` renders frames. `clip(model, qpos, path, camera)` writes an MP4 or GIF.
- `make_media.py`: makes everything in `out/`.

For the clean WAM with a paper palette, stills and clips default to the orthographic C++20 renderer used by both replays. The force-sensor swing-up uses the same renderer with a pure white background. Scenes with unsupported objects or other styles use MuJoCo Filament so the full scene remains visible. Pass `renderer='filament'` or `renderer='classic'` for native perspective views. The interactive viewer approximates the Iris lighting and shadows.

```python
import mujoco
from wam_sim import mjcf
from look import style, render

m = mujoco.MjModel.from_xml_string(style.restyle(mjcf.build(meshes=True)))
d = mujoco.MjData(m)
d.qpos[:7] = [0.45, 0.65, 0.35, 1.7, -0.3, -0.7, 0.0]
mujoco.mj_forward(m, d)
with render.Renderer(m, 1920, 1080, ss=2) as r:      # ss=2: 2x supersampling
    render.save(r.render(d, render.cam((.20, .125, 1.025), 2.45, 133, -20)), 'wam.png')
```

To film a running sim, keep one `Renderer` and call `r.render(d, cam)` every 1/30 s of sim time. Then pass the frames to `render.write(frames, 'out.mp4')`.

```
python look/make_media.py
python -m pytest -q look/test_look.py
```
