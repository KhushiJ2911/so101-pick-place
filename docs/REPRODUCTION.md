# Reproducing the full-mesh experiment

Linux, Python 3.12 and `uv`. FFmpeg and DejaVu Sans are system requirements for the video. MuJoCo uses
EGL by default (tested). OSMesa requires a separate system library and was unavailable on the test machine;
`MUJOCO_GL=osmesa` is supported where that library is installed. No NVIDIA GPU is required.
The pinned PyTorch wheel includes CUDA libraries but this experiment uses CPU.

```bash
uv sync --locked
uv run run.py check
uv run run.py eval --runs 2
uv run run.py full --seeds 42 43 44
uv run run.py confirm
uv run run.py diagnose
uv run run.py report
uv run run.py video
```

`check` verifies asset digests and the compiled robot, exercises the expert on center/corners/edges,
checks scoring controls and deterministic resets, and audits all available canonical data and results.
`eval` uses 20 starts per policy by default (2 above is only a smoke test). `full` uses 300.
Replaying supplied results creates a new directory under `outputs/full-so101/`, printed at startup;
it never overwrites the submitted records. `diagnose`, `report` and `video` use canonical saved results
unless given `--out PATH`. Video rendering verifies each selected saved command sequence first.

Fresh collection, training and evaluation, with no supplied checkpoint reuse:

```bash
uv run run.py collect --out outputs/my-reproduction
uv run run.py train --out outputs/my-reproduction --seeds 42 43 44
uv run run.py full --out outputs/my-reproduction --seeds 42 43 44
uv run run.py confirm --out outputs/my-reproduction
uv run run.py diagnose --out outputs/my-reproduction
uv run run.py report --out outputs/my-reproduction
uv run run.py video --out outputs/my-reproduction
```

Choose a new directory name for another collection. Collection/training refuse to overwrite an existing
dataset/checkpoint. The first 50 successful episodes are used, with every attempted position logged.
The fixed collection seed regenerates the same positions. To vary demonstration sets, change that
seed explicitly in an isolated experiment and retain the metadata; the published three model seeds
all share one collection.

The combined command is:

```bash
uv run run.py reproduce --seeds 42 43 44
```

When canonical data already exists, it creates a fresh output directory, collects, trains, evaluates and
writes a report. It does not render the video or run confirmation/splicing automatically; use the
printed directory with `--out` for those commands. Generated plots and the video are written to
`assets/` in the working checkout, so use a separate checkout if preserving the submitted presentation.
The original code and recorded artifacts remain under `experiment/` and can be audited with
`uv run run.py legacy check`. They use the old stripped-mesh environment and must not be mixed into
new results. The original `act` and `diffusion` Git branches also remain available.

## Runtime on the test machine

The 122,054-parameter controller takes about 18 seconds for 2,000 training updates on one CPU thread.
Nine models take roughly three minutes. The 2,700-trial test takes about 15 minutes, and the
900-trial confirmation about five minutes. High-quality software-rendered video takes substantially
longer than training; allow 10–20 minutes for an uncached film. These are machine-specific estimates.

## Artifact identity

`models/so101/provenance.json` pins upstream assets and their digests. The environment fingerprint covers
the new simulation source, robot XML and asset manifest. Dataset metadata records that fingerprint,
collection seed, array shapes and dataset SHA-256. Each checkpoint contains its own training-subset
normalization, architecture, update budget, seed and dataset identity. Evaluation manifests record the
frozen checkpoint hashes and exact sampled positions before any test is executed. Incompatible model
or dataset fingerprints are rejected.

`results/full-so101/test/trials.csv` contains every autonomous primary-test attempt; `summary.json`
and `RESULTS.md` are derived from those records. Individual compressed rollout archives hold the actual
commands, measured joints, trace values, gripper poses and post-command physics poses. The same records
supply the presentation. The confirmation set is separate; diagnostic expert substitutions are never
included in autonomous success rates.

An interrupted evaluation can be resumed with the identical command plus `--resume`. It requires the
same frozen manifest and only skips complete model files; any unfinished model is rerun on its original
positions. This is recovery of an interrupted job, not a retry of individual failed trials.

Video rendering caches camera frames under `outputs/full-so101/video-cache/`, keyed by recorded physics,
environment and camera configuration. Interrupted video runs can be repeated; a source/evaluation hash
and final MP4 hash guard reuse of a completed film. Encoding writes a pending file before replacing
the presentation. `results/full-so101/training_source.py` archives the exact training-source bytes
whose SHA-256 is recorded in the supplied checkpoints.
