"""Rerun pass for failed grid runs (PREREG change log: divergence fallback).

Reads <log-dir>/failures.jsonl written by scripts/rfid_queue.py and the per-run logs, and prints job lines:
- diverged ("too many non-finite losses"): same args with lr divided by ~3 (1e-3 -> 3e-4, 3e-4 -> 1e-4), once;
  the analysis flags these as lr_fallback (lr below the family's tuned lr). Runs that were already a fallback are
  not retried (they are excluded).
- CUDA out of memory: same args unchanged (an infrastructure failure, not a model outcome); run at low concurrency.
Runs whose output already exists are skipped.

python scripts/rfid_rerun_jobs.py --log-dir results/rfid/logs/grid --kind div > rerun_div.txt
"""
import argparse
import json
import os
import shlex

FALLBACK = {1e-3: 3e-4, 3e-4: 1e-4}


def classify(log_path):
    try:
        t = open(log_path).read()[-20000:]
    except OSError:
        return "missing_log"
    if "out of memory" in t.lower():
        return "oom"
    if "non-finite" in t:
        return "div"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", default="results/rfid/logs/grid")
    ap.add_argument("--kind", choices=["div", "oom", "other"], required=True)
    a = ap.parse_args()
    seen = set()
    for line in open(os.path.join(a.log_dir, "failures.jsonl")):
        j = json.loads(line)
        toks = shlex.split(j["args"])
        out = toks[toks.index("--out") + 1]
        if out in seen or os.path.exists(out):
            continue
        seen.add(out)
        if classify(j["log"]) != a.kind:
            continue
        if a.kind == "div":
            i = toks.index("--lr") + 1
            new = next((v for k, v in FALLBACK.items() if abs(float(toks[i]) - k) < 1e-12), None)
            if new is None:  # already a fallback run: excluded per PREREG
                continue
            toks[i] = f"{new:g}"
        print(shlex.join(toks))


if __name__ == "__main__":
    main()
