"""Job lists for the pre-registered grids (PREREG.md). Output paths are canonical in the config, so runs shared
between grids (e.g. main-grid size m, reactivity 1 == mechanism-grid C=4, delay 2) are listed once.

python scripts/rfid_grid_jobs.py --grid main|mech|eff|all --seeds 0,1,2 > jobs.txt
"""
import argparse
import json

FAMILIES = ["det", "ar", "diff", "rssm", "jepa", "jepa_idm", "ebm"]
DOMAINS = ["arena", "market", "traffic"]
# Domain base dials (PREREG change log 2026-11-20): arena uses the strong-own-effect setting.
BASE = {
    "arena": dict(ego_strength=3.0, noise_scale=0.1),
    "market": dict(ego_strength=1.0),
    "traffic": dict(ego_strength=1.0),
}
OUT = "results/rfid/grid"
# Per-family settings chosen by validation one-step error on the tuning seed (PREREG tuning protocol).
LR = {"det": 1e-3, "ar": 1e-3, "diff": 1e-3, "jepa": 3e-4, "jepa_idm": 3e-4, "ebm": 3e-4, "rssm": 3e-4}
MODEL_KW = {"rssm": json.dumps({"zdim": 64, "kl_weight": 0.1}), "ebm": json.dumps({"steps": 100, "n_levels": 20})}


def job(domain, family, size, ctx, seed, reactivity=1.0, delay=2, strength_mult=1.0, steps=20000):
    dials = dict(BASE[domain])
    dials["ego_strength"] = round(dials["ego_strength"] * strength_mult, 4)
    dials.update(reactivity=reactivity, react_delay=delay)
    ds = ",".join(f"{k}={v}" for k, v in sorted(dials.items()))
    tag = f"{domain}__{family}__{size}__c{ctx}__r{reactivity}__k{delay}__e{strength_mult}__s{seed}"
    return tag, (f"--domain {domain} --dials {ds} --family {family} --size {size} --ctx {ctx} --seed {seed} "
                 f"--steps {steps} --batch 256 --lr {LR[family]}"
                 + (f" --model-kw '{MODEL_KW[family]}'" if family in MODEL_KW else "") + f" --out {OUT}/{tag}.json")


def grid(name, seeds):
    for d in DOMAINS:
        for s in seeds:
            if name in ("main", "all"):
                for f in FAMILIES:
                    for size in ("s", "m", "l"):
                        for r in (0.25, 0.5, 1.0):
                            yield job(d, f, size, 4, s, reactivity=r)
            if name in ("mech", "all"):
                for f in ("det", "jepa", "rssm", "ar"):
                    for c in (1, 4, 16):
                        for k in (0, 2, 4):
                            yield job(d, f, "m", c, s, delay=k)
            if name in ("eff", "all"):
                for f in FAMILIES:
                    for e in (0.1, 0.25, 0.5, 1.0, 2.0):
                        yield job(d, f, "m", 4, s, strength_mult=e)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="all")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--families", default=",".join(FAMILIES))
    a = ap.parse_args()
    seen = set()
    jobs = []
    for tag, line in grid(a.grid, [int(x) for x in a.seeds.split(",")]):
        if tag.split("__")[1] not in a.families.split(","):
            continue
        if tag not in seen:
            seen.add(tag)
            jobs.append((tag, line))
    # expensive families and large sizes first so the tail of the queue is short jobs
    cost = {"ebm": 3, "diff": 2, "rssm": 2}
    jobs.sort(key=lambda t: -(cost.get(t[0].split("__")[1], 1) * {"s": 1, "m": 2, "l": 4}[t[0].split("__")[2]]))
    for _, line in jobs:
        print(line)
