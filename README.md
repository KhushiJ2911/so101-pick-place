# How many demos does an SO-101 need to pick up a cube?

With 10 scripted demos, my camera-based ACT controller missed 14 of 300 starts. With 25 it missed none. I then moved the cube into a 10 × 10 mm corner where earlier policies had struggled. The 25-demo controller missed one of 100 there.

[Two-minute video](assets/comparison.mp4) · [Same failed grasp, before and after](experiment/study/case34.mp4) · [Trial logs](experiment/study/results.md) · [Diffusion branch](https://github.com/KhushiJ2911/so101-pick-place/tree/diffusion)

![Two policies on the same start. The first loses the grasp, the RGB controller completes the pick.](assets/case34.gif)

Both policies saw 50 demos. The left one knew the starting coordinates. The right one used a camera, longer action chunks and three models. I picked this example to show a failure. The table below covers every start.

## How to run

Linux, Python 3.12 and [uv](https://docs.astral.sh/uv/). I ran these on CPU. Rendering uses MuJoCo with EGL.

```bash
git clone -b act https://github.com/KhushiJ2911/so101-pick-place.git
cd so101-pick-place
uv sync --locked
uv run run.py check
uv run run.py eval
```

`check` verifies the saved scores and replays the 50 demonstrations. `eval` loads the camera policies and runs 20 held-out positions per demo count. For the table below, use all 300.

```bash
uv run run.py full        # evaluate the supplied ensembles
uv run run.py reproduce   # collect demos, train nine ACT models and evaluate
uv run run.py baseline    # rerun the 40-position experiment in the film
uv run run.py video       # rebuild the original film with FFmpeg and DejaVu Sans
```

Each evaluation or training run writes to a new directory under `outputs/act/`. For software rendering on a Linux machine with OSMesa, try `MUJOCO_GL=osmesa uv run run.py eval`.

## What changed with more data?

| Demos | Single model, seed 42 | Mean commands, seeds 42–44 |
|---:|---:|---:|
| 10 | 266/300 (88.7%) | [286/300 (95.3%)](experiment/study/rgb_128_10-mean-test.csv) |
| 25 | 287/300 (95.7%) | [300/300 (100%)](experiment/study/rgb_128_25-mean-test.csv) |
| 50 | 297/300 (99.0%) | [300/300 (100%)](experiment/study/rgb_128_50-mean-test.csv) |

I trained [LeRobot ACT](experiment/study/run.py) on the first 10, 25 and 50 trajectories from one collection. Each model got 2,000 updates. At reset, a red mask locates the cube in a 128 × 128 overhead image. The policy gets that pixel centroid and measured joints. Every 22 commands it reads the joints again. The three models see the same observation and I average their commands before moving the arm.

Each column uses the same 300 uniformly sampled positions and one attempt per position. A [pass](experiment/sim.py) requires both jaws to hold the cube above 45 mm near the goal, followed by a clean release and half a second settled within 23 mm of the target.

## What failed?

All 14 ensemble failures came from the 10-demo model. Eleven made contact but missed the lift criterion, two failed placement or release, and one lost the cube in transit.

The [video](assets/comparison.mp4) shows my first experiment. Those policies received the cube's exact starting coordinates and a clock. At 10, 25 and 50 demos they scored [30, 36 and 36 out of 40](experiment/runs.csv). Replacing just the approach with the scripted trajectory fixed [16 of 18 failures](experiment/study/diagnosis.csv) in replay. That led me to test longer action chunks and camera localization.

I'd use 25 demos for this fixed scene. The red cube is stationary and visible at reset. The next test I'd run is to nudge it after the first image and measure whether live feedback recovers the grasp.

[Chunk length, resolution and corner tests](experiment/study/README.md) · [Learned RGB controller](experiment/vision/README.md) · [SO-101 model license](LICENSE.model)

The arm comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101). The [scene builder](experiment/sim.py) uses the collision geometry for rendering, adds the table, cube and goal, and sets the physics timestep to 2 ms. No mesh download or robot hardware is needed.
