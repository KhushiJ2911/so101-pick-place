# SO-101 pick and place with diffusion

This branch trains diffusion and flow-matching policies to pick up a cube and place it at a target with a
simulated SO-101 arm. I used the same 10, 25 and 50 scripted demos as the
[ACT experiments](https://github.com/KhushiJ2911/so101-pick-place/tree/act), with three models:

- LeRobot's conditional 1D U-Net, trained to predict clean action chunks from noisy ones,
- a small diffusion transformer with the same training objective, and
- the U-Net trained with flow matching.

Training and inference run on CPU. The repo includes checkpoints, trial records and the scripts to
collect demos, train the models and evaluate them.

![Results by cube position at 50 demos](assets/positions.svg)

Successes and failures at 50 demos, across three training seeds. Each model runs once on each of the
same 300 unseen starts. The [two-minute video](assets/comparison.mp4) follows two selected starts across
the 10, 25 and 50-demo U-Nets trained with seed 42.

## How to run

Linux, Python 3.12 and [uv](https://docs.astral.sh/uv/). Dependencies are pinned in `pyproject.toml` / `uv.lock`.
MuJoCo renders over EGL. The arm and scene are included; no mesh download or robot hardware is needed.

```bash
git clone -b diffusion https://github.com/KhushiJ2911/so101-pick-place.git
cd so101-pick-place
uv sync --locked
uv run run.py check
uv run run.py eval
```

`check` audits the saved trial records. `eval` runs 20 held-out starts for each of the supplied 10, 25
and 50-demo U-Nets trained with seed 42. Use `--runs 2` for a shorter run.

```bash
uv run run.py full        # replay all 8,100 trials with the supplied checkpoints
uv run run.py reproduce   # collect demos, train 27 models, then run the full evaluation
uv run run.py lighting    # compare raw and exposure-corrected RGB on the same 300 starts
uv run run.py confirm     # test corrected RGB on fresh nominal and randomized-light starts
uv run run.py video       # rebuild the video; needs FFmpeg and DejaVu Sans
```

Each run writes to a new directory under `outputs/diffusion/`. Training and the full evaluation can take hours.
If you already have the ACT branch, use `git switch diffusion`.

## Details

The task uses one red cube, a fixed overhead camera and a fixed placement target. The
[scene builder](experiment/sim.py) adds the table, cube and target to the
[MuJoCo Menagerie SO-101](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101),
using the arm's collision geometry for rendering. Physics runs at a 2 ms timestep; commands run at 20 Hz.

The [training loop](experiment/diffusion/batch.py) uses the first 10, 25 or 50 trajectories from the same
collection. Each model gets 2,000 updates at batch 32, for training seeds 42, 43 and 44.

| Part | Setting |
|---|---|
| Images | first and current 128 × 128 overhead RGB frames |
| Visual encoder | small learned encoder initialized with a red color prior |
| Conditioning | six measured joint positions and two image features per frame |
| Actions | 24 × 6 predicted joint commands; execute the first 22, then observe again |
| U-Net | LeRobot conditional 1D U-Net, channel widths 32 and 64 |
| Transformer | three layers, width 64, four attention heads, feedforward width 128 |
| Diffusion training | cosine noise schedule with 100 steps; predict clean actions |
| Diffusion sampling | eight DDIM steps, starting from Gaussian noise |

The [encoder](experiment/vision/native.py) processes both frames with shared weights. The policy receives
RGB and joints, without simulator cube coordinates. The U-Net and transformer learn to reconstruct the
clean action chunk; the flow model learns the velocity from noise toward that chunk. The last action is
repeated twice to pad the 22-command training chunk to the U-Net's 24-step horizon.

## Results

Each cell below includes three separately trained models evaluated on the same 300 unseen positions:
900 attempts, with one noise seed per start. These are repeated positions across training seeds,
so the 900 attempts are not 900 independent starts. [All first attempts](experiment/diffusion/runs/trials.csv).

| Demos | Diffusion U-Net | Diffusion transformer | Flow matching |
|---:|---:|---:|---:|
| 10 | 568/900 (63.1%) | 807/900 (89.7%) | 504/900 (56.0%) |
| 25 | 793/900 (88.1%) | 803/900 (89.2%) | 613/900 (68.1%) |
| 50 | 797/900 (88.6%) | 806/900 (89.6%) | 608/900 (67.6%) |

The U-Net improved most between 10 and 25 demos. Going from 25 to 50 fixed 75 failed attempts and
introduced 71 new failures on the same starts. The transformer stayed near 90% across dataset sizes;
flow matching was lower in this training setup.

Across all 2,700 U-Net trials, 278 made two-jaw contact without a qualifying lift, 251 never registered
simultaneous contact, ten failed placement or release, and three lost the cube in transit.
Replacing just the approach with scripted commands fixed five of six sampled failures in
[replay](experiment/diffusion/runs/splices.csv).
[Failure counts](experiment/diffusion/runs/audit.csv) · [Scoring code](experiment/sim.py).

These models use live RGB, while the strongest ACT controller uses the starting red-mask centroid and
averages predictions from three models. The branch scores therefore compare complete controllers;
they do not isolate the effect of the action-generation objective.

## Lighting experiment

I selected the 50-demo transformer trained with seed 42 for a separate lighting test. It passed 295/300
nominal starts. Scaling illumination uniformly between 60% and 100% lowered that to 189/300.
Using a fixed tabletop patch to [correct exposure](experiment/vision/exposure.py) raised it to 290/300
on the same positions and noise seeds: 102 rescued picks and one regression.

The correction was chosen after inspecting those failures. With the controller then frozen, it passed
295/300 fresh starts under standard light and 284/300 under randomized light, below the 292/300 target
for each condition. Fifteen of the 16 randomized-light misses made two-jaw contact without a qualifying
lift; one failed placement or release. [Follow-up protocol](experiment/diffusion/runs/exposure.md) ·
[All 1,200 exposure trials](experiment/diffusion/runs/exposure.csv).

Built on [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/),
[LeRobot](https://github.com/huggingface/lerobot) and
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).
The arm model's license is in [LICENSE.model](LICENSE.model).
