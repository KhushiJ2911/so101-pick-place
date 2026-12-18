"""Generate the assignment's short README from saved experiment records."""
import json
from pathlib import Path
import numpy as np
from .sim import ROOT


def write_readme(out):
    out=Path(out)
    summary=json.loads((out/'test/summary.json').read_text())
    primary=sorted([r for r in summary if r['training_seed']==42],key=lambda r:r['demos'])
    failure=json.loads((out/'failure_summary.json').read_text())
    diagnostic=json.loads((out/'diagnostics.json').read_text())
    data=json.loads((out/'dataset.json').read_text())
    updates=json.loads((out/'config-10-42.json').read_text())['steps']
    table='\n'.join(f"| {r['demos']} | {r['successes']}/{r['trials']} | {r['rate']:.1%} | {r['ci95'][0]:.1%}–{r['ci95'][1]:.1%} |" for r in primary)
    means={n:np.mean([r['rate'] for r in summary if r['demos']==n]) for n in (10,25,50)}
    c=failure['categories'];after=c.get('lost in transport',0)+c.get('placement or release',0)
    text=f'''# How much demo data does reliable pick-and-place need?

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
or retries. The architecture and {updates:,}-update training budget are identical.

| Demos | Successful trials | Success rate | Wilson 95% CI |
|---:|---:|---:|---:|
{table}

![Success rate versus demo count](assets/success_rates.png)

Across three training seeds, mean success was **{means[10]:.1%}, {means[25]:.1%} and {means[50]:.1%}**.
Fifty demos was more consistent across these seeds; this does not establish a universal data threshold.
[Per-seed results](results/full-so101/RESULTS.md) ·
[Every test attempt](results/full-so101/test/trials.csv) ·
[Fresh confirmation trials](results/full-so101/confirmation/trials.csv).

## Setup and evaluation

The expert uses bounded inverse kinematics and smooth joint targets. Collection produced
**{data['successful']}/{data['attempted']} successful demos**; the training sets are nested. ACT receives six measured joint angles
and a red-mask centroid from the initial overhead image. This is handcrafted localization, without
simulator object coordinates or live object feedback in the policy. It predicts and executes 22
joint-position commands at 20 Hz before reading the joints again.

Test positions are uniform in a held-out 60 × 70 mm rectangle. Success requires two-jaw contact,
a lift above 45 mm, held transport near the target, release within 23 mm and stable placement for
the final 0.5 seconds. [Exact scoring rule](experiment/full/sim.py).

## Top three failure groups

Across the three primary controllers: **{failure['failures']} failures in {failure['attempts']} attempts** on paired positions.
These describe failed stages, not proven physical causes.

| Failure group | Count | What happened |
|---|---:|---|
| Insufficient lift | {c.get('insufficient lift',0)} | Both jaws contacted the cube, but the qualifying lift failed. |
| Missed grasp | {c.get('missed grasp',0)} | No sampled simultaneous contact with both jaws. |
| After-lift failure | {after} | {c.get('lost in transport',0)} lost in transport; {c.get('placement or release',0)} failed placement or release. |

Replaying {diagnostic['failures_examined']} selected failures with expert approach commands rescued {diagnostic['rescued']['approach']}; replacing everything
through lift rescued {diagnostic['rescued']['through_lift']}. These diagnostic interventions are excluded from policy scores.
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
'''
    (ROOT/'README.md').write_text(text.replace('\n demonstrations','\ndemonstrations'))
    print('Short assignment README generated from saved results.')
