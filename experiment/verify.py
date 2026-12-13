"""Check the submitted dataset, scoring and paired comparison without training."""
import csv
import numpy as np
import sim

data = np.load('data.npz')
assert data['u'].shape == data['q'].shape == (50, 110, 6)
test = list(sim.tests())
assert len(np.unique(np.vstack([data['xy'], [xy for _, xy in test]]), axis=0)) == 90
traces = np.load('traces.npz')
with open('runs.csv') as f:
    rows = list(csv.DictReader(f))
assert len(rows) == len(traces) == 120
for n, expected in [(10, 30), (25, 36), (50, 36)]:
    subset = [r for r in rows if int(r['demos']) == n]
    assert len(subset) == 40
    for i, (region, xy) in enumerate(test):
        row = subset[i]
        assert row['region'] == region and int(row['case']) == i
        np.testing.assert_array_equal([float(row['x']), float(row['y'])], xy)
        h = traces[f'{n}_{i}']
        assert h.shape == (110, 6) and np.isfinite(h).all()
        assert sim.score(h) == row['result']
    assert sum(r['result'] == 'success' for r in subset) == expected
for actions, xy in zip(data['u'], data['xy']):
    sim.reset(*xy)
    history = []
    for command in actions:
        sim.step(command)
        history.append(sim.trace())
    assert sim.score(history) == 'success'
print('Verified 50 expert replays, 40 paired starts and 120 scores.')
