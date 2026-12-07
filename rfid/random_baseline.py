"""Random-choice regret: the expected normalised regret of picking one of the candidate plans uniformly at random.

Rebuilds each main-grid (domain, seed, reactivity) branch set exactly as rfid.run.load_data does (the true objectives
do not depend on the model), checks the mean objective spread against the value stored with the run, and averages
over the 9 test sets per domain, matching the family means in the paper's outcome table. CPU-only, ~10 s.

python -m rfid.random_baseline --runs results/rfid/grid --out results/rfid/analysis/random_regret.json
"""
import argparse
import glob
import json
from pathlib import Path

from .analyze import DOMAINS
from .branches import make_branch_set
from .core import make_env


def random_regret(obj):
    """obj (M,Cn) true objectives. Mean over states with nonzero spread of mean_a (max J - J(a)) / (max J - min J)."""
    J = obj.double()
    mx, mn = J.max(-1).values, J.min(-1).values
    spread = mx - mn
    ok = spread > 1e-12
    return ((mx[:, None] - J) / spread.clamp_min(1e-12)[:, None]).mean(-1)[ok].mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/rfid/grid")
    ap.add_argument("--out", default="results/rfid/analysis/random_regret.json")
    a = ap.parse_args()
    res = {}
    for dom in DOMAINS:
        vals = []
        for f in sorted(glob.glob(f"{a.runs}/{dom}__det__m__c4__r*__k2__e1.0__s*.json")):
            c = (j := json.loads(Path(f).read_text()))["config"]
            env = make_env(dom, device="cpu", **c["dials"])
            cmax = max(16, c["ctx"])
            b = make_branch_set(env, c["eval_states"], c["n_cand"], c["plan_len"], c["horizon"], cmax,
                                1_000_003 * (c["seed"] + 1) + 101, burn_in=max(40, cmax))
            spread = (b["obj"].max(-1).values - b["obj"].min(-1).values).mean().item()
            stored = j["dataset"]["obj_spread"]
            # CPU rebuild vs GPU run: float32 drift only (arena agrees to ~1e-4 relative, market/traffic exactly)
            assert abs(spread - stored) <= 1e-3 * abs(stored), (f, spread, stored)
            vals.append(random_regret(b["obj"]))
        res[dom] = {"regret": sum(vals) / len(vals), "n_test_sets": len(vals)}
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
