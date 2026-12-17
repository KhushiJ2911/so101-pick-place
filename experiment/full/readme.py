"""Build the short submission README from canonical measured results."""
import json
import numpy as np
from pathlib import Path
from .sim import ROOT


def write_readme(out):
    out=Path(out)
    rows=json.loads((out/'test/summary.json').read_text())
    primary=sorted([r for r in rows if r['training_seed']==42],key=lambda r:r['demos'])
    failure=json.loads((out/'failure_summary.json').read_text())
    diagnostic=json.loads((out/'diagnostics.json').read_text())
    collection=json.loads((out/'dataset.json').read_text())
    confirmation=json.loads((out/'confirmation/summary.json').read_text()) if (out/'confirmation/summary.json').exists() else []
    table='\n'.join(f"| {r['demos']} | {r['successes']}/{r['trials']} | {r['rate']:.1%} | {r['ci95'][0]:.1%}–{r['ci95'][1]:.1%} |" for r in primary)
    descriptions={'missed grasp':'No sampled simultaneous contact with both jaws.',
                  'insufficient lift':'Two-jaw contact occurred, but not with the cube above 45 mm.',
                  'lost in transport':'A qualifying lift occurred, but no held sample reached within 35 mm of target.',
                  'placement or release':'Held transport passed, but the final stable-release rule failed.',
                  'perception failure':'The initial image did not contain enough red-mask pixels.'}
    failures='\n'.join(f"| {name.capitalize()} | {count} | {count/failure['failures']:.1%} | {descriptions[name]} |" for name,count in sorted(failure['categories'].items(),key=lambda v:-v[1]))
    confirmation_line='; '.join(f"{r['demos']} demos: {r['successes']}/{r['trials']}" for r in sorted(confirmation,key=lambda r:r['demos']))
    updates=json.loads((out/'config-10-42.json').read_text())['steps']
    r10,r25,r50=primary
    mean_line=''
    finite_line=''
    seed_table=''
    if len(rows)==9:
        perfect=[r for r in rows if r['successes']==r['trials']]
        if perfect:
            r=perfect[0];finite_line=f"The observed {r['successes']}/{r['trials']} at {r['demos']} demos (seed {r['training_seed']}) has a 95% interval of {r['ci95'][0]:.1%}–{r['ci95'][1]:.1%}; it does not establish perfect reliability."
        means={n:np.mean([r['rate'] for r in rows if r['demos']==n]) for n in (10,25,50)}
        mean_line=f'Across three training seeds, mean success was {means[10]:.1%}, {means[25]:.1%} and {means[50]:.1%}; 50 demos was more consistent in this sample.'
        seed_table='| Demos | Seed 43 | Seed 44 | Mean ± SD across seeds 42–44 |\n|---:|---:|---:|---:|\n'
        for n in (10,25,50):
            rates={r['training_seed']:r['rate'] for r in rows if r['demos']==n}
            seed_table+=f'| {n} | {rates[43]:.1%} | {rates[44]:.1%} | {np.mean(list(rates.values())):.1%} ± {100*np.std(list(rates.values()),ddof=1):.1f} pp |\n'
    text=f'''# How much demonstration data does reliable pick-and-place need?

ACT policies trained on 10, 25 and 50 scripted demonstrations pick up a red cube and place it at a fixed
target with the official SO-101 in MuJoCo. This experiment uses the complete robot, including visual
meshes and gripper collision meshes. Training and inference run on CPU.

## Key finding

With the same architecture and {updates:,} updates, the primary seed-42 controller went from **{r10['rate']:.1%} at 10 demos**
to **{r25['rate']:.1%} at 25** and **{r50['rate']:.1%} at 50** on 300 held-out starts. More data helped substantially
between 10 and 25; 50 did not improve this run. {mean_line}
No universal demo threshold is established.

## Demo

![Full SO-101 scripted expert, labeled in the preview](assets/demo.gif)

[Two-minute video](assets/comparison.mp4) · [Robot overview](assets/so101_overview.png) ·
[Selected failure frames](assets/failure_examples.png)

The film labels expert demonstrations, selected autonomous successes/failures and playback speeds.

## Results

Single controllers, training seed 42. Each gets one attempt on the same 300 independent uniform starts;
there are no retries, corrections or expert commands during evaluation.

| Demonstrations | Successful trials | Success rate | Wilson 95% CI |
|---:|---:|---:|---:|
{table}

![Success rate versus demonstrations](assets/success_rates.png)

[Every primary-test attempt](results/full-so101/test/trials.csv) ·
[Per-seed results and edge/interior breakdown](results/full-so101/RESULTS.md) ·
[Training loss](assets/training_loss.png)

{seed_table}
Seeds 43 and 44 repeat training on the same demos and positions, without ensembling. These are paired
comparisons, not additional independent positions. Intervals exclude dataset and hardware variation.
{finite_line}

A fresh confirmation sample, with unchanged seed-42 controllers, gave {confirmation_line}.
[Confirmation records](results/full-so101/confirmation/trials.csv).

## Experimental setup

- **Robot:** official Menagerie SO-101, with its original joints, inertias, actuators and collisions.
  The task adds a tabletop, 30 mm / 25 g cube, target, cameras and lights. Physics timestep: 2 ms
  instead of the upstream 5 ms. [Pinned assets and audit](docs/AUDIT.md).
- **Expert:** bounded numerical IK and smooth joint interpolation; 110 commands at 20 Hz through
  grasp, lift, transfer, release and retreat. {collection['successful']}/{collection['attempted']} collection attempts succeeded;
  [all attempts](results/full-so101/expert_attempts.csv) are logged. Subsets use the first 10/25/50 successes.
- **Observation/action:** six measured joints plus the initial 128 px RGB red-mask centroid;
  six absolute joint targets. Handcrafted localization, without simulator cube coordinates or
  live object feedback. Normalization uses each training subset separately.
- **ACT:** LeRobot implementation, width 64, feedforward 128, four heads, two encoder layers,
  one decoder layer, no VAE/dropout. Batch 32, AdamW, cosine decay. Predict and execute 22 commands
  before reading the joints again (1.1 s).
- **Evaluation:** independent uniform XY in `[.19,.25] × [-.095,-.025]` m. Success requires two-jaw
  contact, lift above 45 mm, held transport within 35 mm of target, then release within 23 mm.
  Final ten samples: resting height, speed below 10 mm/s, open gripper and no jaw contact.
  [Exact rule](experiment/full/sim.py).

## Failure modes

Across the three primary controllers: **{failure['failures']} failures in {failure['attempts']} attempts** on 300 paired positions.
Labels identify failed stages, not physical causes. Both categories tied for third are shown.

| Failed stage | Count | % of failures | Meaning |
|---|---:|---:|---|
{failures}

Saved-command replay reproduced {diagnostic['failures_examined']} selected failures. Replacing approach/descent with expert commands rescued {diagnostic['rescued']['approach']}/{diagnostic['failures_examined']}; replacing closure/lift rescued
{diagnostic['rescued']['closure_lift']}/{diagnostic['failures_examined']}, transfer {diagnostic['rescued']['transfer']}/{diagnostic['failures_examined']}, and everything through lift
{diagnostic['rescued']['through_lift']}/{diagnostic['failures_examined']}. These overlapping diagnostic interventions are excluded from autonomous scores. [Selection and diagnostic records](results/full-so101/diagnostics.csv).

## What I would change next

1. Collect boundary and recovery demos at a fixed data budget.
2. Add live object feedback, testing occlusion and moved cubes.
3. Keep prediction length fixed and shorten execution before replanning.
4. Repeat with independent demo sets, then vary lighting and physics.

Limitations: simulation only, one cube/target/script, narrow workspace, fixed orientation/light and
engineered perception. The expert and evaluator use simulator state; the policy does not get object
state. This does not establish real-world reliability or recovery after a disturbed grasp.

## Reproduction

Linux, Python 3.12, [uv](https://docs.astral.sh/uv/) and working EGL. Video generation needs FFmpeg and
DejaVu Sans. The robot assets are vendored with integrity checks; no model downloads or hardware are needed.

```bash
git clone -b full-so101-act https://github.com/KhushiJ2911/so101-pick-place.git
cd so101-pick-place
uv sync --locked
uv run run.py check                 # robot, expert, dataset and saved-result checks
uv run run.py eval                  # 20 starts per supplied seed-42 controller
uv run run.py full --seeds 42 43 44  # 300 starts per controller
uv run run.py reproduce --seeds 42 43 44  # fresh collection, training, test and report
```

Replays and repeated reproduction use fresh directories under `outputs/full-so101/`, preserving the
submitted results. [Separate collection/training commands, video generation and artifact metadata](docs/REPRODUCTION.md).
[Simulation and pipeline audit](docs/AUDIT.md).

## Additional experiments

[ACT ablations and vision](docs/LEGACY_ACT.md) and
[diffusion/flow matching](https://github.com/KhushiJ2911/so101-pick-place/tree/diffusion)
are preserved legacy studies from the earlier stripped-mesh environment, separate from these results.

## References and licenses

[ACT](https://tonyzhaozh.github.io/aloha/) · [LeRobot](https://github.com/huggingface/lerobot) ·
[MuJoCo](https://mujoco.org/) ·
[Menagerie SO-101](https://github.com/google-deepmind/mujoco_menagerie/tree/3abca2e302625cec9429c49806121ea2855cef81/robotstudio_so101) ·
[Robot asset license (Apache 2.0)](models/so101/LICENSE)
'''
    (ROOT/'README.md').write_text(text)
    print('README generated from saved primary results, confirmation and diagnostics.')
