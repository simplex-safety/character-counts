# Launches one harvest.py worker per GPU (rank i = shard i of len(--devices) shards) and
# waits for all of them. This is the first step of the 1B-token co-activation harvest
# over The Pile behind figures/leiden-core-3Medges-1000M-main.png; merge.py is the second.
#
# The number of devices sets the number of dataset shards, and with it which documents
# each worker reads and the document ids in top_docs.npz. The statistics in results/
# were made with 4 devices.
#
# Inputs: none. Outputs: per-rank partial sums under
# sae_clustering/cooccurrence/results/shards/rank_{i}/ and each worker's stdout/stderr
# in sae_clustering/cooccurrence/results/logs/rank_{i}.log.
#
# Usage (run from the repo root):
#   uv run sae_clustering/cooccurrence/run_shards.py --devices cuda:0 cuda:1 cuda:2 cuda:3
#
# Extra trailing args are passed through to harvest.py (e.g. --sae-specs 11:118 11:60,
# --checkpoints 1000000000).
#
# Needs one GPU per shard; see harvest.py for the runtime.

import argparse
import subprocess
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--devices", nargs="+", default=["cuda:0", "cuda:1", "cuda:2", "cuda:3"])
p.add_argument("--log-subdir", default="logs")
args, passthrough = p.parse_known_args()

HERE = Path(__file__).resolve().parent
log_dir = HERE / "results" / args.log_subdir
log_dir.mkdir(parents=True, exist_ok=True)

procs = []
for rank, device in enumerate(args.devices):
    log_path = log_dir / f"rank_{rank}.log"
    cmd = [sys.executable, str(HERE / "harvest.py"),
           "--rank", str(rank), "--num-shards", str(len(args.devices)),
           "--device", device] + passthrough
    print(f"rank {rank} on {device} -> {log_path}")
    log_f = open(log_path, "w")
    procs.append((rank, subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT), log_f))

failed = False
for rank, proc, log_f in procs:
    code = proc.wait()
    log_f.close()
    print(f"rank {rank} exited with code {code}")
    if code != 0:
        failed = True

sys.exit(1 if failed else 0)
