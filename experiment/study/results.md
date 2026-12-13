## Development results

| Variant | Seed 42 | Seed 43 | Seed 44 | Mean |
|---|---:|---:|---:|---:|
| short | 34/40 | 35/40 | 36/40 | 87.5% |
| base | 36/40 | 38/40 | 33/40 | 89.2% |
| long | 40/40 | 39/40 | 38/40 | 97.5% |
| grid | 35/40 | 35/40 | 39/40 | 90.8% |
| edge | 30/40 | 40/40 | 36/40 | 88.3% |
| fifty | 37/40 | 39/40 | 37/40 | 94.2% |
| phase | 38/40 | 38/40 | 37/40 | 94.2% |
| gridphase | 28/40 | 34/40 | 33/40 | 79.2% |
| rgb_128_10 | 34/40 | 30/40 | 31/40 | 79.2% |
| rgb_32_25 | 38/40 | 38/40 | 32/40 | 90.0% |
| rgb_128_25 | 40/40 | 39/40 | 39/40 | 98.3% |
| rgb_128_50 | 40/40 | 40/40 | 37/40 | 97.5% |
| resnet10 | 17/40 | – | – | 42.5% |
| resnet25 | 24/40 | – | – | 60.0% |
| resnet50 | 34/40 | – | – | 85.0% |

## Uniform held-out starts

| Variant | Pass | Rate | One-sided 95% lower bound | Interior | Edge |
|---|---:|---:|---:|---:|---:|
| base-42 | 276/300 | 92.00% | 88.93% | 174/181 | 102/119 |
| base-mean | 274/300 | 91.33% | 88.18% | 171/181 | 103/119 |
| long-42 | 297/300 | 99.00% | 97.44% | 179/181 | 118/119 |
| long-mean | 300/300 | 100.00% | 99.01% | 181/181 | 119/119 |
| rgb_128_10-42 | 266/300 | 88.67% | 85.20% | 170/181 | 96/119 |
| rgb_128_10-mean | 286/300 | 95.33% | 92.80% | 173/181 | 113/119 |
| rgb_32_25-42 | 270/300 | 90.00% | 86.68% | 174/181 | 96/119 |
| rgb_32_25-mean | 282/300 | 94.00% | 91.23% | 175/181 | 107/119 |
| rgb_128_25-42 | 287/300 | 95.67% | 93.20% | 181/181 | 106/119 |
| rgb_128_25-mean | 300/300 | 100.00% | 99.01% | 181/181 | 119/119 |
| rgb_128_50-42 | 297/300 | 99.00% | 97.44% | 181/181 | 116/119 |
| rgb_128_50-mean | 300/300 | 100.00% | 99.01% | 181/181 | 119/119 |

## Paired changes

- base-42 to long-42 gained 23 and lost 2.
- long-42 to long-mean gained 3 and lost 0.
- rgb_32_25-42 to rgb_128_25-42 gained 19 and lost 2.
- rgb_128_25-mean to rgb_128_50-mean gained 0 and lost 0.

## Initial localization

- 32 px had median 1.29 mm and 95th percentile 2.32 mm.
- 128 px had median 0.38 mm and 95th percentile 0.70 mm.

## Original failure diagnostics

- approach_only rescued 16/18.
- close_lift_only rescued 4/18.
- transfer_only rescued 0/18.
- through_lift rescued 18/18.
- Median pre-close error on passes was 1.30 mm.
- Median pre-close error on failures was 16.49 mm.

## Independent RGB replication

- 50 demos, replication passed 299/300. One-sided 95% exact lower bound 98.43%.
- 50 demos, dim passed 299/300. One-sided 95% exact lower bound 98.43%.
- 25 demos, replication passed 300/300. One-sided 95% exact lower bound 99.01%.
- 25 demos, dim passed 300/300. One-sided 95% exact lower bound 99.01%.

## Exploratory corner challenge

- 50 demos passed 97/100.
- 25 demos passed 99/100.
