from pathlib import Path
import numpy as np
import sim

ROOT = Path('study')
CENTER = np.array([.22, -.06])
SPAN = np.array([.03, .035])

def collect(name, points):
    q, u = [], []
    for xy in points:
        actions = sim.script(*xy)
        sim.reset(*xy)
        states, history = [], []
        for cmd in actions:
            states.append(sim.d.qpos[:6].copy())
            sim.step(cmd)
            history.append(sim.trace())
        assert sim.score(history) == 'success', xy
        q.append(states)
        u.append(actions)
    np.savez(ROOT / f'{name}.npz', q=q, u=u, xy=points)

def fresh(seed, n):
    rng = np.random.default_rng(seed)
    for i in range(n):
        while True:
            point = rng.uniform(-1, 1, 2)
            if (np.abs(point).max() > .8) == (i >= n//2):
                yield CENTER + SPAN*point
                break

if __name__ == '__main__':
    grid = np.linspace(-1, 1, 5)
    collect('grid', [CENTER + SPAN*[x,y] for x in grid for y in grid])
    points = np.array(list(fresh(191, 30)))
    collect('edge', points[5:])
