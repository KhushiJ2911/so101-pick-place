# Validation record — 18 December 2026

Code and result snapshot: `41f45b7`, branch `full-so101-act`. CPU execution, Python 3.12.16,
LeRobot 0.7.0, MuJoCo 3.8.1, Torch 2.15.0. No paid compute or physical hardware.

## Completed experiment checks

- All pinned asset digests match. The compiled model loads 18 meshes, including three jaw collision
  meshes. Robot joints, ranges, gains, force caps, inertias, transforms and collision definitions
  match the unmodified upstream model. Only the task and documented integration/render settings differ.
- The expert passed 15 smoke starts including exact corners, and 50/50 collection attempts.
  Every collected expert command sequence replayed successfully.
- Twenty kinematic targets passed: maximum position residual `2.12e-8` mm and minimum joint-limit
  margin `0.1284` rad. This is kinematic solver accuracy, not physical servo tracking accuracy.
- An independent collection reproduced every saved dataset array exactly on this machine.
- Temporal alignment and per-training-subset state/action/centroid normalizers were checked directly.
  The archived training source matches the checkpoint source hashes.
- Nine independent LeRobot ACT models completed 2,000 updates each. Fixed final checkpoints were used.
- All 3,620 saved policy records were rescored and checked: 2,700 primary-test attempts,
  900 fresh confirmation attempts and 20 development attempts. Positions and model hashes match
  the frozen manifests; selected saved commands replay to identical traces.
- Wilson intervals agree independently with SciPy, including 0/300 and 300/300 controls.
- Ten diagnostic failures replayed exactly before intervention. Expert substitutions remain outside
  autonomous success counts; every episode selected for the film was physically replayed and verified.
- Original legacy audit still passes: 50 old expert replays, 120 old baseline scores and recorded
  ensemble score checks. These are explicitly separate from the restored robot's results.
- The combined reproduction command passed a separate 100-update / 20-start-per-count smoke run.
  Full-budget stages were also executed separately. Native-library stages are isolated in subprocesses.

## Environment limits

EGL rendering works. OSMesa's system library was unavailable on this machine; its failed smoke check
was not used for any reported result. The NVIDIA driver was unavailable, so all policy training and
inference ran on CPU. Interrupted jobs resumed only complete model files under the same frozen
manifest; unfinished models were recomputed deterministically, without replacing individual failures.

## Final presentation and clean checkout

- A clean clone at `/tmp/so101-clean-20261218` installed with `uv sync --locked`, passed the default
  `run.py check` (15 expert starts, 50 expert replays and all 3,620 records), and ran two fresh smoke
  starts per controller. Its Git status remained clean. Smoke trials check execution only; the
  published rates are from the full canonical evaluations.
- Final film: H.264, yuv420p, 1280 × 720, 30 fps, 3,600 frames, exactly 120 seconds, verified with ffprobe.
  Start, manipulation, comparison, failure, result and conclusion frames were inspected. Captions use
  the saved results, identify selected examples, label expert/control clips and disclose playback speed.
- The source/evaluation hash and MP4/GIF hashes match `video_identity.json`. All main README and
  documentation relative links exist; charts and video counts match the primary trial records.

No new lighting, dynamics, ensemble or diffusion experiment is claimed.
