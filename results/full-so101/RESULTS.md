# Full SO-101 results

Environment: `73936df3b712d09b516b5086d0a7044e1601b427150642ea89a201885f9db6cf`

Split: test. Seed 42 is the primary controller; seeds are repeated controllers on paired positions.

| Demos | Training seed | Success | Rate | Wilson 95% interval |
|---:|---:|---:|---:|---:|
| 10 | 42 | 227/300 | 75.7% | 70.5%–80.2% |
| 25 | 42 | 299/300 | 99.7% | 98.1%–99.9% |
| 50 | 42 | 297/300 | 99.0% | 97.1%–99.7% |
| 10 | 43 | 214/300 | 71.3% | 66.0%–76.2% |
| 25 | 43 | 279/300 | 93.0% | 89.5%–95.4% |
| 50 | 43 | 298/300 | 99.3% | 97.6%–99.8% |
| 10 | 44 | 159/300 | 53.0% | 47.4%–58.6% |
| 25 | 44 | 293/300 | 97.7% | 95.3%–98.9% |
| 50 | 44 | 300/300 | 100.0% | 98.7%–100.0% |

## Paired changes (seed 42)

| Comparison | Recovered | Regressed | Exact McNemar p |
|---|---:|---:|---:|
| 10 → 25 | 73 | 1 | 7.94e-21 |
| 25 → 50 | 1 | 3 | 0.625 |
| 10 → 50 | 70 | 0 | 1.69e-21 |

## Primary failure stages

Across 900 attempts by the three seed-42 controllers, with the same positions repeated at each demo count.

| Category | Count | Fraction of failures |
|---|---:|---:|
| insufficient lift | 36 | 46.8% |
| missed grasp | 33 | 42.9% |
| lost in transport | 4 | 5.2% |
| placement or release | 4 | 5.2% |

## Edge vs interior

| Demos | Seed | Edge success | Interior success |
|---:|---:|---:|---:|
| 10 | 42 | 61/91 | 166/209 |
| 25 | 42 | 90/91 | 209/209 |
| 50 | 42 | 88/91 | 209/209 |

## Training seed variability

- 10 demos: mean 66.7%; standard deviation across 3 seeds 12.0 percentage points.
- 25 demos: mean 96.8%; standard deviation across 3 seeds 3.4 percentage points.
- 50 demos: mean 99.4%; standard deviation across 3 seeds 0.5 percentage points.

Intervals describe position sampling for a frozen controller, not uncertainty across demonstration datasets or hardware. No results are pooled as independent positions across seeds.
