"""Common start positions and diffusion noise for each policy, one attempt each."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
import runpy

import numpy as np

LOG = Path("diffusion/runs")
COUNTS = (10, 25, 50)
FAMILIES = ("dp", "flow", "dit")
SEEDS = (42, 43, 44)


def points():
    return np.random.default_rng(60127).uniform([.19, -.095], [.25, -.025], (300, 2))


def check():
    starts = points()
    with np.load("data.npz") as data:
        assert len(np.unique(np.vstack([data["xy"], starts]), axis=0)) == 350
    seen = set()
    counts = defaultdict(Counter)
    with (LOG / "trials.csv").open() as f:
        for r in csv.DictReader(f):
            k, n, s, i = r["policy"], int(r["demos"]), int(r["seed"]), int(r["case"])
            assert k in FAMILIES and n in COUNTS and s in SEEDS and 0 <= i < 300
            assert (k, n, s, i) not in seen and int(r["sampling_seed"]) == 31300 + i
            seen.add((k, n, s, i))
            assert np.max(np.abs(starts[i] - [float(r["x"]), float(r["y"])])) < 1e-10
            counts[k, n][r["result"]] += 1
    assert len(seen) == 8100
    with (LOG / "audit.csv").open() as f:
        for r in csv.DictReader(f):
            c = counts[r["policy"], int(r["demos"])]
            assert sum(c.values()) == 900 and all(int(r[key]) == c[key] for key in c)
            print(r["policy"], r["demos"], c["success"], "/ 900")
    with (LOG / "lighting.csv").open() as f:
        paired = list(csv.DictReader(f))
    assert len(paired) == 300
    assert sum(r["baseline"] == "success" for r in paired) == 189
    assert sum(r["result"] == "success" for r in paired) == 290
    print("Verified 8,100 trials and 300 paired lighting records.")


def rollout(agent, xy, noise, exposure=None, capture=None):
    import sim
    from study.camera import image
    sim.reset(*xy)
    frame = image()
    if exposure is not None:
        exposure.reset(frame)
        frame = exposure(frame)
    agent.reset(frame, noise)
    history = []
    for chunk in range(5):
        if chunk:
            frame = image()
            if exposure is not None:
                frame = exposure(frame)
        cmds = agent.predict(sim.d.qpos[:6], frame)
        assert cmds.shape == (22, 6) and np.isfinite(cmds).all()
        for cmd in cmds:
            sim.step(cmd)
            history.append(sim.trace())
            if capture:
                capture(history[-1])
    return sim.score(history), np.asarray(history)


def lighting(runs):
    import sim
    from diffusion.predict import Controller
    from vision.exposure import Exposure
    agent = Controller("dit", 50, 42)
    exposure = Exposure()
    lamps = [lamp for field in ("ambient", "diffuse", "specular")
             for lamp in (getattr(sim.m.vis.headlight, field), getattr(sim.m, "light_" + field))]
    initial = [lamp.copy() for lamp in lamps]
    rng = np.random.default_rng(691214)
    pts = rng.uniform([.19, -.095], [.25, -.025], (300, 2))
    factors = rng.uniform(.60, 1., 300)
    scores = [0, 0]
    try:
        with open("lighting.csv", "w") as f:
            out = csv.writer(f)
            out.writerow(["case","x","y","light","noise","raw","corrected"])
            for i, xy in enumerate(pts[:runs]):
                for lamp, base in zip(lamps, initial):
                    lamp[:] = base*factors[i]
                results = [rollout(agent, xy, 92000+i, exp)[0] for exp in (None, exposure)]
                out.writerow([i, *xy, factors[i], 92000+i, *results])
                for j, result in enumerate(results):
                    scores[j] += result == "success"
    finally:
        for lamp, base in zip(lamps, initial):
            lamp[:] = base
    print(f"Raw {scores[0]}/{runs}, corrected {scores[1]}/{runs}")


def run(command, runs):
    if command == "video":
        from film import render
        return render()
    if command == "lighting":
        return lighting(runs or 300)
    if command == "reproduce":
        runpy.run_module("sim", run_name="__main__")
        from vision.capture import capture
        capture()
    from diffusion.batch import fit, summarize
    from diffusion.predict import Controller
    if command == "reproduce":
        images = summarize(np.load("vision/images.npz")["rgb"])
    quick = command == "eval"
    starts = points()[:runs or (20 if quick else 300)]
    with open("trials.csv", "w", buffering=1) as f:
        out = csv.writer(f)
        out.writerow(["policy","demos","seed","case","x","y","sampling_seed","result","peak_z","final_error"])
        import sim
        for k in (("dp",) if quick else FAMILIES):
            for n in COUNTS:
                for seed in ((42,) if quick else SEEDS):
                    if command == "reproduce":
                        # A fresh run directory holds copies of the supplied weights.
                        (LOG / f"{k}-{n}-{seed}.pt").unlink(missing_ok=True)
                        fit(k, n, seed, images)
                    agent = Controller(k, n, seed)
                    passed = 0
                    for i, xy in enumerate(starts):
                        result, h = rollout(agent, xy, 31300+i)
                        out.writerow([k,n,seed,i,*xy,31300+i,result,h[:,2].max(),
                                      np.linalg.norm(h[-1,:2]-sim.GOAL)])
                        passed += result == "success"
                    print(k,n,seed,f"{passed}/{len(starts)}",flush=True)
