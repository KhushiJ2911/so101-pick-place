# Experiment E revisited

[Paired test results](results.md) · [Camera views](views.png) · [Side-by-side replay](overhead.mp4) · [Controller](controller.py)

**The full-resolution ensemble passed 300/300 uniform starts and 300/300 different starts with randomized lighting and exposure correction.** The original ResNet passed 227/300 on the first set. A smaller single live policy reached 298/300 and 299/300 respectively. These are simulator results for a stationary red cube. Even 300/300 gives a one-sided 95% lower confidence bound of 99.01% under that sampling rule.

![First attempt failures](comparison.png)

The video compares the original model with the single live policy on development case 20. The full-resolution ensemble is the default in controller.py. The standard-light comparison uses uncorrected images. The second set uses exposure correction. The comparison changes both the encoder and, for the ensemble, the number of models. It does not isolate the effect of resolution alone.

## What the camera sees

![Two cameras at the five ACT decisions](views.png)

The overhead view shows the cube clearly at reset. The arm then occludes it, and the goal lies outside the crop. A lower side view sees the transport. Each input is a MuJoCo RGB render from the same SO-101 task. The side camera is also used for visualization in the video.

All controllers receive measured joints and camera information. The policy never receives a simulator cube pose, segmentation ID, binary color mask, expert action, elapsed time or success flag. The simulator uses coordinates to place the cube and measure results. For a stationary red cube, the opening frame is informative. Moving objects, alternative colors, physical calibration errors and recovery after an unexpected slip remain untested.

## How the policies work

Every model uses 50 demonstrations, 22 target angles per joint per decision at 20 Hz and five decisions per episode. All new networks use the LeRobot ACT transformer from the earlier study with a jointly optimized image encoder. The encoder supplies continuous spatial features via LeRobot's environment feature input. The only supervision is imitation of commanded joint angles. The original frozen ResNet-18 uses LeRobot's built-in image input.

| Model | Inputs at decision time |
|---|---|
| resnet | Original 128 px overhead RGB with frozen ImageNet ResNet-18 |
| initial | First overhead frame retained throughout, plus current joint feedback |
| live | Current overhead RGB only, plus joints |
| memory | Opening and current overhead frames |
| dual | Opening overhead frame and current side frame |
| compact | Same two views with one bounded attention map and training noise on features and joints |
| native | Opening and current overhead frames, with a single learned attention map per view at 128 px |

The first four new variants average pixels to 32 × 32 and use four trainable color projections followed by spatial softmax and weighted pixel locations. They start from color contrasts. Compact and native use a red-versus-green initialization suited to this task. This is a deliberate color prior. Native groups pixels by quantized chromatic differences, then learns how much weight each group receives. Storing counts and sums of pixel locations preserves the spatial mean of the quantized attention map. There is no hard foreground threshold. Native also changes the feature representation, so any gain cannot be attributed solely to resolution.

The scalar exposure adjustment measures the brightness of a fixed tabletop patch in the reset frame relative to the median from training. It applies one gain to the episode. This assumes a stable camera, visible reference patch and constant lighting within each rollout. The controller still uses new RGB at each decision.

## Evaluation design

The 40 original starts are development cases. The 300 uniform comparison starts use seed 60127. The live-only single model was selected on development performance, with seed 43 winning a tie against 44. Averaged controllers use seeds 42, 43 and 44 trained on the same data and average their physical commands before execution. The original baseline is a single model. Comparing it to an ensemble combines encoder and inference changes.

The live ensemble faced 100 new starts under normal light and again at 65% light intensity. It passed 94 and 22 respectively. After that finding, exposure compensation recovered 96 passes on the same dim starts and 97 on a separate 100-start randomized-light check. An additional 300 paired starts vary intensity from 60% to 100% using seed 127609. The single live model and native ensemble were frozen before their own randomized evaluations. Native was added as a follow-up to the comparison, so shared evaluation sets should not be treated as a blind competition.

Scores count autonomous first attempts under the original strict lift, placement and settling rule. Repeated starts across controllers or lighting conditions are paired. No result here establishes a real-world failure rate. In particular, the long chunk leaves 1.1 seconds between visual decisions.

## Run locally

Use a disposable copy of the act branch after uv sync --locked on Linux with EGL. The original ResNet baseline requires torchvision's ImageNet V1 weights. The new policies can run offline. The camera caches and policy weights are included. The commands below regenerate the study and overwrite matching outputs.

```bash
source .venv/bin/activate
cd experiment
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2 MUJOCO_GL=egl
python vision/capture.py
python vision/side.py
python vision/train_rgb.py live initial memory dual compact native
python vision/sweep.py
python vision/test_rgb.py dev compact
python vision/test_rgb.py fresh resnet
python vision/compare.py fresh initial live memory dual compact native
python vision/single.py
python vision/validate.py
python vision/checklight.py
python vision/locked.py live
python vision/locked.py native
python vision/results.py > vision/results.md
python vision/chart.py
python vision/verify.py
python vision/views.py
python vision/replay.py live 20
```

Use the supplied models with 128 × 128 RGB arrays and six joint readings in radians. Call reset once at the start. Each predict call returns a 22 × 6 sequence of absolute targets for simulation. The code has not been tested on physical hardware.

```python
from vision.controller import VisualACT
agent = VisualACT(mode='native', seeds=(42,43,44), calibrate=True)
agent.reset(opening_rgb)
commands = agent.predict(measured_joints, current_rgb)
```
