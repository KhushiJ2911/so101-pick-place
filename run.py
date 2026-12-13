"""Reproduce a run in a separate directory. Never overwrite submitted results."""
import argparse
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "experiment"
METHOD = (SRC / "method.txt").read_text().strip()


def main():
    parser = argparse.ArgumentParser(description=f"SO-101 / {METHOD}")
    parser.add_argument("command", choices=["check", "eval", "reproduce", "full", "video", "lighting", "confirm"])
    parser.add_argument("--runs", type=int, default=None, help="paired starts per checkpoint for eval")
    args = parser.parse_args()
    if args.runs is not None and (args.command not in ("eval","lighting") or not 1 <= args.runs <= 300):
        parser.error("--runs is for eval and lighting only and must be between 1 and 300")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "LP_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(SRC))
    import protocol

    if args.command == "check":
        os.chdir(SRC)
        protocol.check()
        return
    parent = ROOT / "outputs" / METHOD
    parent.mkdir(parents=True, exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix=args.command + "-", dir=parent))
    print("Run directory:", dest, flush=True)
    shutil.copytree(SRC, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    os.chdir(dest)
    sys.path[0] = str(dest)
    protocol.run(args.command, args.runs)


if __name__ == "__main__":
    main()
