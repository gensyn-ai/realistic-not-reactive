#!/usr/bin/env python
"""Pack many rfid.run jobs onto GPUs.

  python scripts/rfid_queue.py --jobs jobs.txt --gpus 8 --per-gpu 4 --log-dir results/rfid/logs [--dry-run]

jobs.txt: one rfid.run CLI argument string per line (each must contain --out PATH); blank lines and '#' comments are
ignored. Jobs whose --out exists are skipped. Up to --per-gpu jobs run concurrently on each of --gpus devices
(CUDA_VISIBLE_DEVICES=<i>); slots are refilled as jobs finish. Each job logs to <log-dir>/<out-stem>.log; failures are
recorded in <log-dir>/failures.jsonl (and do not stop the queue). A progress line is printed every --progress seconds.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path


def parse_jobs(path):
    jobs = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        toks = shlex.split(line)
        if "--out" not in toks or toks.index("--out") + 1 >= len(toks):
            raise SystemExit(f"job without --out: {line}")
        jobs.append((toks, toks[toks.index("--out") + 1]))
    return jobs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jobs", required=True)
    p.add_argument("--gpus", type=int, default=1, help="number of devices (0 = CPU only, one slot group)")
    p.add_argument("--gpu-ids", default="", help="comma-separated device ids (default 0..gpus-1)")
    p.add_argument("--per-gpu", type=int, default=4)
    p.add_argument("--log-dir", default="results/rfid/logs")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--progress", type=float, default=60.0)
    p.add_argument("--poll", type=float, default=2.0)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)

    jobs = parse_jobs(a.jobs)
    todo = [(t, o) for t, o in jobs if not Path(o).exists()]
    n_skip = len(jobs) - len(todo)
    ids = [s for s in a.gpu_ids.split(",") if s] or [str(i) for i in range(a.gpus)] or [""]
    slots = [(g, k) for g in ids for k in range(a.per_gpu)]
    print(f"[queue] {len(jobs)} jobs, {n_skip} skip (output exists), {len(todo)} to run on {len(ids)} device(s) "
          f"x {a.per_gpu} slots", flush=True)
    if a.dry_run:
        for t, o in jobs:
            print(("skip " if Path(o).exists() else "run  ") + " ".join(shlex.quote(x) for x in t))
        return 0

    log_dir = Path(a.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    fail_log = log_dir / "failures.jsonl"
    running = {}          # slot -> (Popen, out, start, logfile handle, toks)
    pending = list(todo)
    n_ok = n_fail = 0
    t0 = last = time.time()
    durations = []
    try:
        while pending or running:
            for slot in slots:
                if slot in running or not pending:
                    continue
                toks, out = pending.pop(0)
                if Path(out).exists():
                    continue
                env = dict(os.environ)
                if slot[0] != "":
                    env["CUDA_VISIBLE_DEVICES"] = slot[0]
                env.setdefault("OMP_NUM_THREADS", "2")
                fh = open(log_dir / (Path(out).stem + ".log"), "w")
                fh.write(" ".join(shlex.quote(x) for x in toks) + "\n")
                fh.flush()
                proc = subprocess.Popen([a.python, "-m", "rfid.run", *toks], stdout=fh, stderr=subprocess.STDOUT,
                                        env=env)
                running[slot] = (proc, out, time.time(), fh, toks)
            for slot, (proc, out, st, fh, toks) in list(running.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                fh.close()
                dt = time.time() - st
                del running[slot]
                if rc == 0 and Path(out).exists():
                    n_ok += 1
                    durations.append(dt)
                else:
                    n_fail += 1
                    with open(fail_log, "a") as f:
                        f.write(json.dumps({"out": out, "rc": rc, "seconds": dt, "device": slot[0],
                                            "args": " ".join(shlex.quote(x) for x in toks),
                                            "log": str(log_dir / (Path(out).stem + ".log"))}) + "\n")
                    print(f"[queue] FAILED rc={rc} {out}", flush=True)
            now = time.time()
            if now - last >= a.progress or (not pending and not running):
                last = now
                avg = sum(durations) / len(durations) if durations else float("nan")
                left = len(pending) + len(running)
                eta = avg * left / max(len(slots), 1) if durations else float("nan")
                print(f"[queue] {time.strftime('%H:%M:%S')} done {n_ok} failed {n_fail} running {len(running)} "
                      f"pending {len(pending)} | elapsed {(now - t0) / 60:.1f} min, avg job {avg / 60:.1f} min, "
                      f"eta {eta / 60:.1f} min", flush=True)
            if pending or running:
                time.sleep(a.poll)
    except KeyboardInterrupt:
        for proc, *_ in running.values():
            proc.terminate()
        raise
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
