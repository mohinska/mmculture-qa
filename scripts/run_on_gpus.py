"""Run shell commands at the same time, one per GPU (Kaggle T4 x2), and wait for all of them.

Usage:  python scripts/run_on_gpus.py --logs /kaggle/working "python scripts/run_vlm.py ... --split dev" "python ..."
Command i sees only GPU i (CUDA_VISIBLE_DEVICES=i), its output goes to <logs>/gpu<i>.log. The progress (the last
tqdm line of each log) is printed every --every seconds. Exits non-zero if any command failed, after all have ended.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


def last_line(log: Path) -> str:
    """Last progress line of a log (tqdm rewrites its line with a carriage return)."""
    lines = log.read_text(errors="replace").replace("\r", "\n").strip().splitlines()
    return lines[-1][-120:] if lines else "(no output yet)"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("commands", nargs="+", help="one shell command per GPU, in GPU order")
    ap.add_argument("--logs", type=Path, default=Path("."), help="folder for gpu<i>.log")
    ap.add_argument("--every", type=int, default=300, help="seconds between progress prints")
    args = ap.parse_args()

    args.logs.mkdir(parents=True, exist_ok=True)
    jobs = []
    for gpu, cmd in enumerate(args.commands):
        log = args.logs / f"gpu{gpu}.log"
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
        with open(log, "w") as out:  # the child keeps its own copy of the file handle
            jobs.append((gpu, log, subprocess.Popen(cmd, shell=True, env=env, stdout=out, stderr=subprocess.STDOUT)))
        print(f"gpu{gpu}: {cmd}", flush=True)

    while any(job.poll() is None for _, _, job in jobs):
        time.sleep(args.every)
        for gpu, log, _ in jobs:
            print(f"gpu{gpu}: {last_line(log)}", flush=True)

    failed = [(gpu, log, job.returncode) for gpu, log, job in jobs if job.returncode != 0]
    for gpu, log, code in failed:
        tail = "\n".join(log.read_text(errors="replace").replace("\r", "\n").splitlines()[-30:])
        print(f"\ngpu{gpu} failed (exit {code}), end of {log}:\n{tail}", file=sys.stderr)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
