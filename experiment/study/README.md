# Where the grasp goes wrong

**25 demos were enough for the three-model RGB centroid controller to pass both 300-position samples in this simulator.** It also passed the dim-light repeat and missed one of 100 targeted corner starts. The 25-demo replication was added after inspecting the 50-demo results. This is evidence for the fixed task, not a universal data threshold.

[Results and confidence bounds](results.md) · [Case 34 replay](case34.mp4) · [Original failure interventions](diagnosis.csv)

## Isolate the error before changing the policy

The original networks failed 18 times in 120 trials. We replayed their recorded commands from identical initial conditions and spliced in the expert's commands for selected portions. Replacing the approach alone fixed **16 of 18**. Replacing closure and lift fixed four. Replacing transfer fixed zero. Replacing everything through lift fixed all 18. These interventions overlap and are diagnostic only. All policy scores below use autonomous first attempts.

Median distance between the actual and expert grasp centers just before closure was 16.49 mm on failures and 1.30 mm on successes. This is a 3D distance between two trajectories. It includes displacement caused by earlier contacts, so it cannot establish which joint caused an error.

## Compare approaches

All variants keep the original 20 Hz control, physics and success test. The original 40 balanced positions became development cases. The comparison uses 300 new independent uniform starts from the same rectangle. Edge cases receive their natural frequency here. Compare policies within each split. A second set of 300 new starts tests the frozen 50-demo RGB ensemble and, in a follow-up, the 25-demo ensemble under nominal light and with ambient, diffuse and specular intensities multiplied by 0.65. Each lighting condition reuses the same starts.

- **short, base, long** use 25 random demos with 5, 10 and 22 actions per prediction. Each executes the whole chunk. Prediction and execution lengths move together. A 22-step chunk starting at index 22 spans closure and most of the lift. This helps avoid replanning mid-grasp but leaves 1.1 seconds between observations. Each variant gets 2,000 updates of 32 chunks, so longer chunks see more supervised action targets per update. The experiment measures the combined change.
- **grid, edge, fifty** keep 10 steps and compare a 5×5 lattice, 10 interior plus 15 outer-band starts, and 50 random demonstrations. Each layout uses one fixed set of starts. Seeds vary training, not data collection.
- **phase, gridphase** predict residuals after subtracting per-timestep mean commands and dividing by per-timestep joint deviations. This uses the known synchronized script duration.
- **rgb_SIZE_N** uses a fixed overhead RGB frame at reset and measured joints at each 22-step boundary. A red mask provides two scaled pixel coordinates with a constant zero for the third input. No clock, simulator pose or expert commands enter the policy. 32 px is area-downsampled from 128 px at the same field of view. The metric localization diagnostic projects the centroid onto the cube's top plane and compares with simulator truth only for scoring. The policy receives the centroid directly. It cannot see a later slip.
- **resnetN** uses live 128 px RGB and joints with LeRobot ACT. A frozen ImageNet ResNet-18 supplies 4×4 spatial features every 22 steps. Training features are cached. This one-seed feasibility test uses the same 2,000 updates and no clock or cube coordinates. The camera is often blocked by the approaching arm, as seen in [these development frames](camera.png), sampled every ten steps. This test changes the representation and observation timing simultaneously.
- **42** is a fixed single training seed. **mean** averages the physical joint commands predicted by three separately trained ACT policies (42, 43, 44) at each decision. The ensemble uses the same demonstrations and costs about three times as many policy forward passes. It does not vote on completed rollouts. The original script used two CPU threads. These comparisons retrain with one and vectorize input preparation, so even the same seed can differ slightly.

Intervals are per frozen controller and sampled positions. They exclude variation across training sets, hardware, new objects and untested disturbances. A perfect sample still has a nonzero failure-rate upper bound. Avoid pooling repeated positions across models or lights.

## Reproduction

Run the commands below from a disposable copy of the act branch after uv sync --locked. Use Linux with EGL. The ResNet experiment also needs the torchvision ImageNet V1 weights, downloaded automatically if available. The other experiments run offline. Training scripts reuse study checkpoints when present except for resnet.py. For a fresh run use a copy with the study .pt files removed. Scripts overwrite the corresponding CSVs.

```bash
source .venv/bin/activate
cd experiment
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
python study/data.py
python study/camera.py
python study/run.py base grid phase gridphase long short edge fifty
python study/run.py rgb_128_25 rgb_32_25 rgb_128_50 rgb_128_10
python study/resnet.py
python study/diagnose.py
python study/confirm.py base long
python study/confirm.py rgb_128_25 rgb_128_50 rgb_32_25 rgb_128_10
python study/stress.py
python study/corner.py
python study/chart.py
python study/report.py > study/results.md
python study/replay.py
```

The replay compares two complete systems on a deliberately selected failure. Use the paired tables to assess individual changes. The original two-minute video documents the first experiment.

## What changed reliability?

![Failures on the same 300 starts](reliability.png)

With a single 25-demo state policy, the 22-action controller reduced failures from 24 to three. On the development set it outperformed shorter chunks for every training seed. A grid alone produced a small average change, and weighting the edge produced 30 to 40 successes depending on seed. Global coverage cannot explain every grasp error.

The RGB centroid's median localization error fell from 1.29 mm to 0.38 mm as the input grew from 32 to 128 pixels. On 25 demos the single-seed score improved from 270 to 287 of 300. Averaging three policies raised the 128-pixel score to 300/300. Averaging did not always help. The 10-action state baseline lost two successes overall.

The 50-demo RGB ensemble passed the first 300, then missed case 252 in both lighting conditions on the independent sample. It placed the cube 2.8 mm from center but reached 13.25 mm/s in one of the final ten frames, above our 10 mm/s limit. [Final motion trace](replication-case252.csv). The original rule stands.

After seeing failures near the minimum X and Y limits, we sampled 100 new starts in the 10 × 10 mm corner there. The 25-demo ensemble passed 99 and the 50-demo ensemble passed 97. Both missed the same extreme start. This is a targeted stress test. Its failure rate does not estimate performance across the full workspace.

The live frozen ResNet policy scored 17, 24 and 34 out of 40 with 10, 25 and 50 demos. The stronger centroid controller relies on one known color and a fixed, unobstructed starting view. Neither result establishes robust recovery from an object moving mid-trajectory. For the next iteration, include boundary demonstrations near x = 190 mm and compare a second camera angle during descent. [Research and sources](research.md)
