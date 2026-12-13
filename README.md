# SO-101 pick and place with diffusion

The U-Net went from 63% to 88% when I increased the dataset from 10 to 25 demos. Doubling it again changed the score by less than half a point. On the same starts, the 50-demo model fixed 75 failures and introduced 71 new ones.

[Two-minute replay](assets/comparison.mp4) · [All first attempts](experiment/diffusion/runs/trials.csv) · [ACT branch](https://github.com/KhushiJ2911/so101-pick-place/tree/act)

| Demos | LeRobot diffusion U-Net | Diffusion transformer | Flow matching |
|---:|---:|---:|---:|
| 10 | 568/900 (63.1%) | 807/900 (89.7%) | 504/900 (56.0%) |
| 25 | 793/900 (88.1%) | 803/900 (89.2%) | 613/900 (68.1%) |
| 50 | 797/900 (88.6%) | 806/900 (89.6%) | 608/900 (67.6%) |

Each cell covers three separately trained models on the same 300 unseen starts. Each start gets one noise seed. The video follows two selected positions across the three U-Net checkpoints trained with seed 42.

![Success and failure across three seeds at 50 demos](assets/positions.svg)

## How to run

Linux, Python 3.12, [uv](https://docs.astral.sh/uv/) and MuJoCo with EGL. The checkpoints run on CPU. If you already cloned the ACT branch, switch with `git switch diffusion`.

```bash
git clone -b diffusion https://github.com/KhushiJ2911/so101-pick-place.git
cd so101-pick-place
uv sync --locked
uv run run.py check
uv run run.py eval
```

`check` audits the saved trial records. `eval` runs 20 held-out positions each for the 10, 25 and 50 demo U-Nets using seed 42. Try `--runs 2` for a quick check.

```bash
uv run run.py full        # replay the 8,100 trials with the supplied checkpoints
uv run run.py reproduce   # collect demos, train 27 models, then run the full test
uv run run.py lighting    # replay 300 positions with and without exposure correction
uv run run.py confirm     # 300 new starts per lighting condition, corrected RGB
uv run run.py video       # render the two-minute replay with FFmpeg and DejaVu Sans
```

Each run gets a new folder under `outputs/diffusion/`. Training and the full evaluation can take hours. The [training loop](experiment/diffusion/batch.py) uses LeRobot's conditional 1D U-Net with a local DDIM sampler. The small transformer and the flow objective are separate experiments. All models use 2,000 updates, the first 10, 25 or 50 scripted demos, measured joints, and opening and current 128 px overhead RGB. The [encoder](experiment/vision/native.py) starts with a red color prior. Every 22 commands the policy sees the scene again. It never receives the cube coordinates.

## What failed?

Across the 2,700 U-Net trials, 278 picks made two-jaw contact without a qualifying lift, 251 never registered simultaneous contact, and 10 failed placement or release. Three more lost the cube in transit. [Scoring code](experiment/sim.py) · [Counts by dataset size](experiment/diffusion/runs/audit.csv)

Replacing just the approach fixed five of six sampled U-Net failures in [offline replay](experiment/diffusion/runs/splices.csv). I'd try putting more loss weight on the first 26 commands and measure how many previously successful starts regress.

## What happens when the light changes?

I selected the 50-demo transformer trained with seed 42 for a separate test. It passed 295/300 nominal starts. With illumination scaled uniformly between 60% and 100%, it passed 189/300. I used the brightness of a fixed tabletop patch to [adjust each frame](experiment/vision/exposure.py). On the same positions with the same noise, the score rose to [290/300](experiment/diffusion/runs/lighting.csv). That rescued 102 picks and broke one. This paired replay measures a fix chosen after seeing the failures. It still falls short of my 292/300 target.

On [two fresh sets](experiment/diffusion/runs/exposure.md) the frozen controller passed **295/300 under standard light** and **284/300 under randomized light**. I required 292/300 on each set. Fifteen of the 16 misses under randomized light made two-jaw contact but failed the lift criterion. The remaining pick failed placement or release. [All 1,200 exposure trials](experiment/diffusion/runs/exposure.csv)

[MuJoCo SO-101 model license](LICENSE.model) · [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/) · [LeRobot](https://github.com/huggingface/lerobot)

The arm comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101). The [scene builder](experiment/sim.py) uses the collision geometry for rendering, adds the table, cube and goal, and sets the physics timestep to 2 ms. No mesh download or robot hardware is needed.
