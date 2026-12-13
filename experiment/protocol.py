"""Camera ACT is the main experiment. The video replays the earlier state baseline."""
import csv
from pathlib import Path
import runpy

COUNTS = (10, 25, 50)


def check():
    runpy.run_module("verify", run_name="__main__")
    import numpy as np
    starts = np.random.default_rng(77813).uniform([.19, -.095], [.25, -.025], (300, 2))
    for n, expected in zip(COUNTS, (286, 300, 300)):
        with open(f"study/rgb_128_{n}-mean-test.csv") as f:
            rows = list(csv.DictReader(f))
        assert [int(r["case"]) for r in rows] == list(range(300))
        np.testing.assert_allclose([[float(r["x"]), float(r["y"])] for r in rows], starts)
        passed = sum(r["result"] == "success" for r in rows)
        assert passed == expected
        print(f"RGB ACT / {n} demos / {passed}/300")


def run(command, runs):
    if command == "baseline":
        # Fresh subprocesses keep the simulator and training RNG separate.
        import subprocess
        import sys
        for script in ("sim.py", "train.py", "evaluate.py"):
            subprocess.run([sys.executable, script], check=True)
        return
    if command == "video":
        runpy.run_module("video", run_name="__main__")
        return
    if command == "reproduce":
        runpy.run_module("sim", run_name="__main__")
        runpy.run_module("study.camera", run_name="__main__")
    from study.confirm import confirm, points
    from study.run import fit
    starts = points()[:runs or (20 if command == "eval" else 300)]
    for n in COUNTS:
        name = f"rgb_128_{n}"
        if command == "reproduce":
            for seed in (42, 43, 44):
                print("Training", name, seed, flush=True)
                fit(name, seed)
        confirm((name, "mean"), "replay", starts)
        with Path(f"study/{name}-mean-replay.csv").open() as f:
            passed = sum(r["result"] == "success" for r in csv.DictReader(f))
        print(f"{n} demos / {passed}/{len(starts)}", flush=True)
