# Experiment versions

The current submission is [full/](full/), invoked by the repository's `run.py`. It loads every official
SO-101 visual and collision mesh and uses fresh datasets and checkpoints under `results/full-so101/`.

The other files here (`sim.py`, `train.py`, `evaluate.py`, `study/`, `vision/` and their recorded artifacts)
are preserved **legacy experiments with stripped meshes**. Their results do not describe the restored
robot. Do not load those checkpoints into `full.sim.Sim`. The original versions are also preserved on
the `act` and `diffusion` branches. See [the restoration audit](../docs/AUDIT.md).
