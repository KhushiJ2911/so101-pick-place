> Legacy stripped-mesh environment. These results and visuals are not the restored full-model experiment.

# SO-101 pick and place

This repo trains ACT policies to pick up a cube and place it at a target with a simulated SO-101 arm.
I used 10, 25 and 50 scripted demonstrations to compare how much data the controller needs, then tested
changes to the action chunk length, camera input and policy averaging. Training and inference run on CPU.

This branch contains the ACT experiments. The [diffusion branch](https://github.com/KhushiJ2911/so101-pick-place/tree/diffusion)
contains the U-Net, diffusion transformer and flow-matching experiments on the same task.

![State controller and camera controller on the same start](https://github.com/KhushiJ2911/so101-pick-place/blob/91b900d/assets/case34.gif)

Left: the original ACT controller, given the cube's starting coordinates. Right: the camera controller with
longer action chunks and predictions averaged across three models. Both use 50 demos. This is a selected
failure of the original controller; several parts of the controller changed between the two runs.
[Replay](https://github.com/KhushiJ2911/so101-pick-place/blob/91b900d/experiment/study/case34.mp4) · [Original two-minute video](https://github.com/KhushiJ2911/so101-pick-place/blob/91b900d/assets/comparison.mp4)

## How to run

Linux, Python 3.12 and [uv](https://docs.astral.sh/uv/). Dependencies are pinned in `pyproject.toml` / `uv.lock`.
MuJoCo renders over EGL. The arm and scene are included; no mesh download or robot hardware is needed.

```bash
git clone -b act https://github.com/KhushiJ2911/so101-pick-place.git
cd so101-pick-place
uv sync --locked
uv run run.py check
uv run run.py eval
```

`check` verifies the saved scores and replays the 50 demonstrations. `eval` runs the supplied camera
ensembles on 20 held-out starts for each demo count. Use `--runs 2` for a shorter run.

```bash
uv run run.py full        # all 300 starts per demo count
uv run run.py reproduce   # collect demos, train nine models, then evaluate
uv run run.py baseline    # collect, train and evaluate the original state controller
uv run run.py video       # rebuild the original video; needs FFmpeg and DejaVu Sans
```

Each run writes to a new directory under `outputs/act/`. For software rendering with OSMesa, use
`MUJOCO_GL=osmesa uv run run.py eval`.

## Details

The task uses one red cube, a fixed overhead camera and a fixed placement target. The
[scene builder](https://github.com/KhushiJ2911/so101-pick-place/blob/91b900d/experiment/sim.py) adds the table, cube and target to the
[MuJoCo Menagerie SO-101](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101),
using the arm's collision geometry for rendering. Physics runs at a 2 ms timestep; commands run at 20 Hz.

The main controller is a small [LeRobot ACT](https://github.com/huggingface/lerobot) model, configured in
[experiment/study/run.py](https://github.com/KhushiJ2911/so101-pick-place/blob/91b900d/experiment/study/run.py):

| Part | Setting |
|---|---|
| Camera input | red-mask centroid from a 128 × 128 overhead RGB image at reset |
| Robot state | six measured joint positions, updated at each prediction |
| Transformer | width 64, feedforward width 128, four attention heads, two encoder layers |
| Actions | predict and execute 22 joint commands, then read the joints again |
| Training | 2,000 updates, batch 32, AdamW, no VAE or dropout |
| Data | first 10, 25 or 50 trajectories from the same scripted collection |
| Ensemble | train seeds 42, 43 and 44; average their predicted joint commands |

The camera supplies pixel coordinates from the red mask. The policy does not receive simulator cube
coordinates or a clock. It keeps the first camera observation for the whole episode, so it cannot observe
a later slip or a moved cube. A separate [live RGB experiment](https://github.com/KhushiJ2911/so101-pick-place/blob/91b900d/experiment/vision/README.md) tests learned
visual features.

## Results

Each controller runs once on each of the same 300 uniformly sampled, unseen cube positions.
A pass requires two-jaw contact and a lift above 45 mm near the goal, followed by release and half a second
settled within 23 mm of the target. The full rule is in [sim.py](https://github.com/KhushiJ2911/so101-pick-place/blob/91b900d/experiment/sim.py).

| Demos | Single model, seed 42 | Mean commands, seeds 42–44 |
|---:|---:|---:|
| 10 | 266/300 (88.7%) | 286/300 (95.3%) |
| 25 | 287/300 (95.7%) | 300/300 (100%) |
| 50 | 297/300 (99.0%) | 300/300 (100%) |

Trial records and further comparisons are in [experiment/study/](https://github.com/KhushiJ2911/so101-pick-place/blob/91b900d/experiment/study/results.md).
The ensemble uses three forward passes per prediction and the same demos as the single model.

The original controller used exact starting coordinates and a clock. It scored 30, 36 and 36 out of
40 starts at 10, 25 and 50 demos. Replaying its failures with just the approach replaced by scripted
commands fixed 16 of 18 misses. This led to the chunk-length and camera experiments: with 25 demos,
longer chunks reduced single-model state-controller failures from 24 to three on 300 starts. Increasing
the centroid image from 32 to 128 px raised the single-model camera score from 270 to 287/300.

Of the 14 misses of the 10-demo camera ensemble, eleven made contact without a qualifying lift,
two failed placement or release, and one lost the cube in transit.
The 25-demo ensemble also passed a second 300-position sample under nominal and dim light, and scored
99/100 on a targeted 10 × 10 mm corner sample. That corner test was chosen after inspecting earlier
failures. These results cover a fixed scene and stationary cube; they do not measure recovery after an
object moves. [Ablations, failure replays and follow-up tests](https://github.com/KhushiJ2911/so101-pick-place/blob/91b900d/experiment/study/README.md).

Built on [ACT](https://tonyzhaozh.github.io/aloha/), [LeRobot](https://github.com/huggingface/lerobot)
and [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).
The arm model's license is in [LICENSE.model](https://github.com/KhushiJ2911/so101-pick-place/blob/91b900d/LICENSE.model).
