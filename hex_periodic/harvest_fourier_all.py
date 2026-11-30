# Run harvest_fourier.py for a list of (model, corpus) pairs, handing out jobs to GPUs as
# they become free.
#
# With no --models and no --corpora it runs the 17 harvests the blog figures need:
#   hex        the 12 models of the all-models heatmap figure (DEFAULT_MODELS)
#   prose      gemma-2-9b, gemma-4-31B, qwen3-8b
#   digits     gemma-2-9b
#   letters1t  gemma-2-9b
# With --models and/or --corpora it runs every (model, corpus) combination of the two lists
# (--models defaults to the 12 models, --corpora to hex).
#
# Output: data/fourier/<corpus>/<org--model>/{data.npz, metadata.json} (written by
# harvest_fourier.py) and one log per job in data/fourier/logs/.
# Pairs whose data.npz exists are skipped unless --no-skip-completed is given.
#
# Usage (from the repo root):
#   uv run hex_periodic/harvest_fourier_all.py --devices cuda:0 cuda:1 cuda:2 cuda:3
#   uv run hex_periodic/harvest_fourier_all.py --models gemma-2-9b gemma-4-31B qwen3-8b --corpora prose
# Needs GPUs. Per job: 1-2.5 minutes for 8-9B models, 7-9 minutes for gemma-2-27b and
# gemma-4-31B, plus model load.

import argparse
import subprocess
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
with open(HERE.parent / "models.yaml") as f:
    MODEL_CONFIGS = yaml.safe_load(f)

# the 12 models of the all-models heatmap figure (3x4 grid, grouped by family)
DEFAULT_MODELS = [
    "gemma-2-2b", "gemma-2-9b", "gemma-2-27b", "gpt2",
    "qwen3-4b", "qwen3-8b", "qwen3-14b", "pythia-410m",
    "gemma-4-E2B", "gemma-4-E4B", "gemma-4-31B", "llama-3.1-8b",
]
# every (model, corpus) harvest a blog figure reads
BLOG_PAIRS = ([(model, "hex") for model in DEFAULT_MODELS]
              + [(model, "prose") for model in ["gemma-2-9b", "gemma-4-31B", "qwen3-8b"]]
              + [("gemma-2-9b", "digits"), ("gemma-2-9b", "letters1t")])

parser = argparse.ArgumentParser(description="Run Fourier heatmap harvests for a list of (model, corpus) pairs")
parser.add_argument("--models", nargs="+", default=None)
parser.add_argument("--corpora", nargs="+", default=None)
parser.add_argument("--devices", nargs="+", default=["cuda:0"])
parser.add_argument("--no-skip-completed", action="store_true")
args = parser.parse_args()

if args.models is None and args.corpora is None:
    pairs = BLOG_PAIRS
else:
    pairs = [(model, corpus) for model in (args.models or DEFAULT_MODELS) for corpus in (args.corpora or ["hex"])]

jobs = []
for model, corpus in pairs:
    hf_name = MODEL_CONFIGS[model]["hf_name"]
    npz = HERE / "data" / "fourier" / corpus / hf_name.replace("/", "--") / "data.npz"
    if npz.exists() and not args.no_skip_completed:
        print(f"skip {model}/{corpus} (done)")
        continue
    jobs.append((model, corpus))
print(f"{len(jobs)} jobs across {len(args.devices)} devices")

log_dir = HERE / "data" / "fourier" / "logs"
log_dir.mkdir(parents=True, exist_ok=True)

running = {}  # device -> (proc, model, corpus)
failed = []
while jobs or running:
    for device in args.devices:
        if device not in running and jobs:
            model, corpus = jobs.pop(0)
            log = log_dir / f"log_{model}_{corpus}.txt"
            cmd = [sys.executable, str(HERE / "harvest_fourier.py"),
                   "--model", model, "--corpus", corpus, "--device", device]
            print(f"[{device}] start {model}/{corpus} (log: {log.name})")
            running[device] = (subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT), model, corpus)
    for device in list(running):
        proc, model, corpus = running[device]
        if proc.poll() is not None:
            status = "done" if proc.returncode == 0 else f"FAILED (rc={proc.returncode})"
            print(f"[{device}] {model}/{corpus} {status}")
            if proc.returncode != 0:
                failed.append((model, corpus))
            del running[device]
    time.sleep(5)

if failed:
    print(f"FAILED jobs: {failed}")
    sys.exit(1)
print("All jobs complete.")
