# Diffusion transformer with exposure correction

Single frozen checkpoint, 50 demonstrations, training seed 42, eight DDIM steps.
Each row shows first attempts. Only the fresh splits are independent confirmation.

| Test | Raw | Corrected | Rescued | Regressed | 95% lower bound |
|---|---:|---:|---:|---:|---:|
| lighting | 189/300 | 290/300 | 102 | 1 | — |
| uniform | 295/300 | 295/300 | 0 | 0 | — |
| fresh_light | — | 284/300 | — | — | 92.01% |
| fresh_uniform | — | 295/300 | — | — | 96.53% |

1200 of 1,200 trials recorded. Both fresh splits require at least 292/300.

- lighting — unstable grasp (8), lost in transfer (1), no lift (1)
- uniform — unstable grasp (5)
- fresh_light — unstable grasp (15), placement or release (1)
- fresh_uniform — unstable grasp (4), no lift (1)
