# Live RGB evaluation

## Development starts

| Model | 42 | 43 | 44 | Averaged commands |
|---|---:|---:|---:|---:|
| resnet | 34/40 | – | – | – |
| initial | 37/40 | 35/40 | 40/40 | 36/40 |
| live | 36/40 | 40/40 | 40/40 | 38/40 |
| memory | 36/40 | 39/40 | 37/40 | 35/40 |
| dual | 35/40 | 38/40 | 38/40 | 37/40 |
| compact | 36/40 | – | – | 38/40 |
| native | – | – | – | – |

## First attempts on matched uniform starts

| Model | Pass | Rate | 95% lower bound | Miss | Unstable | Transfer | Release |
|---|---:|---:|---:|---:|---:|---:|---:|
| resnet 42 | 227/300 | 75.7% | 71.24% | 23 | 38 | 8 | 4 |
| initial mean | 280/300 | 93.3% | 90.46% | 9 | 11 | 0 | 0 |
| live 43 | 298/300 | 99.3% | 97.92% | 0 | 2 | 0 | 0 |
| live mean | 293/300 | 97.7% | 95.66% | 1 | 6 | 0 | 0 |
| memory mean | 283/300 | 94.3% | 91.62% | 10 | 7 | 0 | 0 |
| dual mean | 292/300 | 97.3% | 95.24% | 1 | 7 | 0 | 0 |
| compact mean | 289/300 | 96.3% | 94.00% | 4 | 6 | 0 | 1 |
| native mean | 300/300 | 100.0% | 99.01% | 0 | 0 | 0 | 0 |

Bounds use the one-sided exact binomial method per frozen policy. Shared starts are paired. Model selection and training uncertainty are excluded.

## Independent live ensemble check

- replication passed 94/100 on the same 100 new positions.
- dim passed 22/100 on the same 100 new positions.

## Paired comparison

The live ensemble gained 70 and lost 4 relative to ResNet. It passed 96/102 edge starts and 197/198 interior starts.

## Exposure tests

- corrected passed 96/100.
- mixed passed 97/100.

## Second 300 starts with random lighting

- live-50-43 passed 299/300 (99.67%). One-sided 95% lower bound 98.43%.
- native-50-mean passed 300/300 (100.00%). One-sided 95% lower bound 99.01%.
