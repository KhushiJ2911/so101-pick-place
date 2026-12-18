# Restoration audit

The original ACT branch is preserved at `91b900d`; diffusion is preserved at `75db2d7`.
The new experiment lives in `experiment/full/` and `results/full-so101/` on `full-so101-act`.
The old implementation, datasets, checkpoints, trial records and videos are legacy artifacts. They have
not been relabeled as full-model measurements. `docs/LEGACY_ACT.md` preserves the old main README.

## Findings and changes

| Finding | Impact | Resolution |
|---|---|---|
| `experiment/sim.py` removes mesh assets and every geom with a mesh attribute | Visual links and three physical gripper collision meshes disappear | Vendor the unchanged official robot XML and all 18 STL assets from a pinned Menagerie commit; verify file SHA-256 digests |
| Camera and video code set every `geom_group` to zero | Collision proxies appear alongside the detailed visuals after restoration; red collision proxies could corrupt perception | Preserve model groups; use renderer options to show groups 0–2 and hide 3–4 |
| Jaw contacts are recognized by substrings in geom names | Unnamed collision mesh contacts are ignored | Classify active collision geoms by fixed/moving jaw body IDs, count distinct jaw identities; exclude the camera mount body |
| Legacy checkpoints have no environment identifier | An old policy can silently be evaluated in changed dynamics | Separate directories and checkpoint schema, hash environment source, robot XML and asset manifest; refuse mismatches |
| Legacy video is 960 × 540 and documents an earlier state-controller experiment | Main visual does not represent the final camera controller or restored robot | New 1280 × 720, 30 fps, 120 s film from fresh recorded rollouts, with selection and speed labels |
| Legacy entry point selects ensemble results by default | Single-controller comparison is hard to identify | New primary comparison uses independent seed-42 models; seed variability is reported separately |
| Empty red detections used to return zero coordinates | Perception loss could masquerade as a valid center location | Explicit detection exception, reported as a failed attempt during evaluation |
| IK uses global running simulation data | Solving IK can change a partially executed episode | Use separate MuJoCo data for numerical kinematics; regression check confirms an active reset state is unchanged |
| Existing state and action arrays were recorded before/after commands respectively | Alignment is already correct; must not regress during restoration | Explicit `q[t]` before `u[t]`; save post-command physics separately and check `q[t+1] == physics[t,:6]` |
| Legacy q and u share action-derived normalization | Consistent between old training and inference, but not separate state statistics | Fit separate state, action and centroid statistics within each nested training subset; store them with each policy |
| Legacy fixed scene scores were presented beside a different video/controller | Easy to overinterpret controller and environment comparisons | Main README and film use only the new environment and primary trial CSVs; older studies are linked with a legacy label |
| Combined collection then training shares native rendering/training libraries | The single-process reproduction path segfaulted after collection on this machine | Run collection, training, evaluation and reporting in isolated subprocesses; load Torch before rendering in the check command |

## Model and task

Pinned upstream: `google-deepmind/mujoco_menagerie@3abca2e302625cec9429c49806121ea2855cef81`,
`robotstudio_so101/`. `models/so101/provenance.json` records SHA-256 digests for vendored files.
The old `experiment/original.xml` matches the upstream robot XML apart from a trailing blank line.
The issue was the loader's removal of meshes, rather than a different source robot.

Robot joints, joint ranges, actuators, force limits, servo gains, friction, damping, link masses,
inertias, transforms and both primitive and mesh collision definitions remain upstream values.
The simulation timestep changes from 5 ms to 2 ms; 25 integration steps implement each 20 Hz command.
The task adds a neutral tabletop plane, a 30 mm / 25 g dynamic cube, fixed target, cameras and lights.
Rendering quality and lighting differ from the old experiment. The artificial base cylinder is absent.
These changes do not make the restored environment physically identical to the stripped-mesh one.

The grasp center is the gripper body origin plus its rotation times `[.006, 0, -.094]` m.
The original opening/closing targets (.48/.12 rad), bounded IK targets and nine-stage 110-command
trajectory were retained after the full-model expert passed the smoke positions. No grasp attachment,
object teleportation, forced contact, extra weld, or policy-time object-state assignment is used.
The cube position is set only during episode reset. Presentation playback sets recorded states for
rendering only; those images never feed back into evaluated policies.

## Audit scope and checks

Reviewed the root README, entry point and dependencies, the complete original robot XML, original
simulation / training / evaluation / protocol / video, and the study and vision data, camera,
training, controller, confirmation and diagnosis paths. `docs/source_inventory.json` indexes all
Python modules parsed during the audit. Reviewed diffusion branch README, training and sampler as
legacy context; diffusion is not retrained in the restored environment.

Checks in `experiment/full/verify.py` compare compiled full-model robot properties against the
unmodified upstream model, verify all mesh digests, identify the three gripper collision meshes,
replay all collected expert commands, confirm camera feature and temporal alignment, check identical
seeded test positions, recompute every saved trial verdict and confidence interval, and replay
selected saved policy command sequences. The film replays and verifies every episode it selects.
The scoring smoke suite also includes positive and negative synthetic trajectories and deterministic
physical reset/replay checks. These controls check the metric implementation; only physical autonomous
rollouts contribute to measured policy performance.

No old numerical result is assumed to be evidence for the restored model.

[Executed checks and clean-checkout validation](VALIDATION.md).
