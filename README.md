# How much demo data does reliable pick-and-place need?

A simulated SO-101 picks up a red cube and places it at a fixed target. I collected scripted
demonstrations and trained LeRobot ACT with 10, 25 and 50 demos, then tested first-attempt success
on held-out cube positions. The robot uses the complete official visual and collision meshes.
Everything runs on a laptop CPU; no hardware or paid compute is needed.

## Demo

**[Watch the full two-minute video: successes and failures](assets/comparison.mp4)**

[![Same held-out start: the 10-demo policy fails while the 25- and 50-demo policies succeed](assets/demo.gif)](assets/comparison.mp4)

The preview shows autonomous policies on the same start. In the full film, **0:35–1:10** compares
10/25/50-demo policies, and **1:10–1:35** replays genuine grasp, lift, transport and release failures.
Expert demonstrations, selected examples and playback speeds are labeled.

## Results

Each seed-42 policy gets one attempt on the same 300 unseen positions, without expert assistance
or retries. The architecture and 2,000-update training budget are identical.

| Demos | Successful trials | Success rate | Wilson 95% CI |
|---:|---:|---:|---:|
| 10 | 227/300 | 75.7% | 70.5%–80.2% |
| 25 | 299/300 | 99.7% | 98.1%–99.9% |
| 50 | 297/300 | 99.0% | 97.1%–99.7% |

![Success rate versus demo count](assets/success_rates.png)

Across three training seeds, mean success was **66.7%, 96.8% and 99.4%**.
Fifty demos was more consistent across these seeds; this does not establish a universal data threshold.
[Per-seed results](results/full-so101/RESULTS.md) ·
[Every test attempt](results/full-so101/test/trials.csv) ·
[Fresh confirmation trials](results/full-so101/confirmation/trials.csv).

## Setup and evaluation

The expert uses bounded inverse kinematics and smooth joint targets. Collection produced
**50/50 successful demos**; the training sets are nested. ACT receives six measured joint angles
and a red-mask centroid from the initial overhead image. This is handcrafted localization, without
simulator object coordinates or live object feedback in the policy. It predicts and executes 22
joint-position commands at 20 Hz before reading the joints again.

Test positions are uniform in a held-out 60 × 70 mm rectangle. Success requires two-jaw contact,
a lift above 45 mm, held transport near the target, release within 23 mm and stable placement for
the final 0.5 seconds. [Exact scoring rule](experiment/full/sim.py).

## Top three failure groups

Across the three primary controllers: **77 failures in 900 attempts** on paired positions.
These describe failed stages, not proven physical causes.

| Failure group | Count | What happened |
|---|---:|---|
| Insufficient lift | 36 | Both jaws contacted the cube, but the qualifying lift failed. |
| Missed grasp | 33 | No sampled simultaneous contact with both jaws. |
| After-lift failure | 8 | 4 lost in transport; 4 failed placement or release. |

Replaying 10 selected failures with expert approach commands rescued 7; replacing everything
through lift rescued 10. These diagnostic interventions are excluded from policy scores.
[Failure investigation](results/full-so101/diagnostics.csv).

## What I would change next

Collect boundary and recovery demos, add live visual feedback, and compare shorter execution
horizons while keeping prediction length fixed. Validate each change on fresh starts and independent
demo collections. Current limits: one cube, target and scripted strategy, fixed lighting, a narrow
workspace and simulation-only evidence. Finite success rates do not establish perfect reliability.

## Run

Linux, Python 3.12, [uv](https://docs.astral.sh/uv/) and EGL. Video generation needs FFmpeg and DejaVu Sans.

```bash
git clone -b full-so101-act https://github.com/KhushiJ2911/so101-pick-place.git
cd so101-pick-place
uv sync --locked
uv run run.py check
uv run run.py eval                         # 20 held-out starts per controller
uv run run.py reproduce --seeds 42 43 44    # fresh demos, training and full test
```

[Full reproduction commands](docs/REPRODUCTION.md) · [Model and pipeline audit](docs/AUDIT.md).
The [earlier ACT/vision studies](docs/LEGACY_ACT.md) and
[diffusion branch](https://github.com/KhushiJ2911/so101-pick-place/tree/diffusion) use the legacy
stripped-mesh environment and are separate from these results.

Built on [ACT](https://tonyzhaozh.github.io/aloha/), [LeRobot](https://github.com/huggingface/lerobot),
[MuJoCo](https://mujoco.org/) and
[Menagerie SO-101](https://github.com/google-deepmind/mujoco_menagerie/tree/3abca2e302625cec9429c49806121ea2855cef81/robotstudio_so101).
[Robot asset license](models/so101/LICENSE).
