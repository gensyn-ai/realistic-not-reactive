"""Exploratory analyses for the write-up (NOT pre-registered; reported as such).

python -m rfid.explore --runs results/rfid/grid --out results/rfid/explore
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .analyze import DOMAINS, FAMILIES, REALISM, boot_tau, load_runs, tau_within_levels, _clean


def tau_ci(sub, x, y, sgn, B, rng):
    sub = sub[np.isfinite(sub[y])].reset_index(drop=True)
    return {"tau": tau_within_levels(sub, x, y, sgn), "ci": boot_tau(sub, x, y, sgn, B, rng), "n": int(len(sub))}


GRID_QUEUES = ["grid_a", "grid_b", "grid_c", "rerun_div1", "rerun_div2", "rerun_oom1"]
PREP_QUEUES = ["pilot2", "tune", "tune_lr", "tune_rssm"]
# post-review seeds 3-5 ran on two 4-GPU pods at once; queues within a pod share its GPUs
S345_POD_QUEUES = [["seeds345_a", "seeds345_b", "seeds345_c", "seeds345_rerun_div_p0", "seeds345_rerun_oom"],
                   ["seeds345_a_pod1", "seeds345_b_pod1", "seeds345_c_pod1", "seeds345_rerun_div_p1"]]
_STATUS = re.compile(r"^\[queue\] (\d\d):(\d\d):(\d\d) .*elapsed ([0-9.]+) min")
_DEVICES = re.compile(r"to run on (\d+) device")


def queue_window(text, rollover_h=12):
    """(start_min, end_min, n_devices) of one rfid_queue.py log, in minutes from 00:00 of the first day.

    The status lines carry a clock time and the elapsed minutes since the queue started, but no date. All queues in
    this study ran in one overnight window, so a start clock earlier than `rollover_h` is placed on the next day."""
    lines = [m for m in map(_STATUS.match, text.splitlines()) if m]
    dev = _DEVICES.search(text)
    if not lines or not dev:
        return None
    h, mi, se, el = lines[0].groups()
    start = int(h) * 60 + int(mi) + int(se) / 60 - float(el)
    if start < rollover_h * 60:
        start += 24 * 60
    return start, start + float(lines[-1].group(4)), int(dev.group(1))


def occupied_gpu_hours(windows):
    """GPU-hours the devices were held: union of the queues' time windows x devices (queues share the same GPUs)."""
    ws = sorted(w for w in windows if w)
    total, cur = 0.0, None
    for a, b, n in ws:
        if cur and a <= cur[1]:
            cur = (cur[0], max(cur[1], b), max(cur[2], n))
        else:
            if cur:
                total += (cur[1] - cur[0]) * cur[2]
            cur = (a, b, n)
    if cur:
        total += (cur[1] - cur[0]) * cur[2]
    return total / 60


def s345_compute(log_dir):
    """GPU-hours and wall hours of the post-review seeds 3-5 (sum over pods of each pod's occupancy)."""
    pods = [[queue_window((Path(log_dir) / f"{q}_queue.out").read_text()) for q in qs
             if (Path(log_dir) / f"{q}_queue.out").exists()] for qs in S345_POD_QUEUES]
    pods = [w for w in pods if w]
    if not pods:
        return {}
    allw = [w for ws in pods for w in ws]
    return {"gpu_hours_occupied_s345": sum(occupied_gpu_hours(ws) for ws in pods),
            "wall_hours_s345": occupied_gpu_hours([(a, b, 1) for a, b, _ in allw]),
            "n_devices_s345": sum(max(n for _, _, n in ws) for ws in pods)}


def queue_compute(log_dir):
    log_dir = Path(log_dir)
    win = {q: queue_window((log_dir / f"{q}_queue.out").read_text()) for q in GRID_QUEUES + PREP_QUEUES
           if (log_dir / f"{q}_queue.out").exists()}
    grid = [win.get(q) for q in GRID_QUEUES]
    return {"gpu_hours_occupied_grid": occupied_gpu_hours(grid),
            "wall_hours_grid": occupied_gpu_hours([(a, b, 1) for a, b, _ in filter(None, grid)]),
            "n_devices": max(n for _, _, n in filter(None, grid)),
            "gpu_hours_occupied_prep": occupied_gpu_hours([win.get(q) for q in PREP_QUEUES]),
            **s345_compute(log_dir),
            "queues": {q: None if w is None else {"start_min": round(w[0], 1), "end_min": round(w[1], 1),
                                                 "devices": w[2]} for q, w in win.items()}}


def seed_sensitivity(main_all, B, rng, targets=(("react_nmse_bc", 1.0), ("total_nmse_bc_others", 1.0))):
    """E10: uncertainty from independent replications. A seed sets the training worlds, validation and test worlds,
    branch states and model initialisation (rfid.run: one dataset cache per (domain, dials, seed)), so seeds are
    independent data-and-test-world replications; the simulator definitions and the configuration grid are shared.
    Per domain and target: tau within each seed (63 models), mean over seeds with a t-interval over seeds, a cluster
    bootstrap that resamples whole seeds, the original-seed (0-2) and new-seed (3+) pooled tau with the run bootstrap."""
    from scipy import stats as st
    out = {}
    for d in DOMAINS:
        s = main_all[main_all.domain == d]
        seeds = sorted(s.seed.unique())
        out[d] = {"seeds": [int(x) for x in seeds]}
        for y, sg in targets:
            per = {int(k): tau_within_levels(g.reset_index(drop=True), "mean_rank", y, sg) for k, g in s.groupby("seed")}
            v = np.array(list(per.values()))
            n = len(v)
            half = float(st.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
            groups = {k: g for k, g in s.groupby("seed")}
            boots = []
            for _ in range(B):
                pick = rng.choice(seeds, len(seeds), replace=True)
                boots.append(tau_within_levels(pd.concat([groups[k] for k in pick], ignore_index=True), "mean_rank",
                                               y, sg))
            orig, new = s[s.seed <= 2].reset_index(drop=True), s[s.seed > 2].reset_index(drop=True)
            out[d][y] = {"per_seed": per, "mean": float(v.mean()), "t_ci": [float(v.mean() - half), float(v.mean() + half)],
                         "pooled_all": tau_ci(s.reset_index(drop=True), "mean_rank", y, sg, 300, rng),
                         "seed_cluster_ci": [float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))],
                         "orig_seeds": tau_ci(orig, "mean_rank", y, sg, 300, rng),
                         "new_seeds": tau_ci(new, "mean_rank", y, sg, 300, rng) if len(new) else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/rfid/grid")
    ap.add_argument("--out", default="results/rfid/explore")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--logs", default="results/rfid/logs")
    ap.add_argument("--extra-runs", default="results/rfid/grid_s345",
                    help="extra main-grid seeds (added after review; used only in E10, never in the pre-registered tests)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    df, _ = load_runs(a.runs)
    df = df[~df.diverged]
    main_ = df[df.in_main]
    res = {}
    # E1: realism vs direct capture (alpha) and reaction capture (beta); higher alpha/beta = better -> negate
    res["E1_capture_tau"] = {}
    for d in DOMAINS:
        s = main_[main_.domain == d].reset_index(drop=True)
        res["E1_capture_tau"][d] = {
            y: {x: tau_ci(s, x, y, sg, a.B if x == "mean_rank" else 200, rng) for x in REALISM + ["mean_rank"]}
            for y, sg in [("alpha", -1.0), ("beta", -1.0), ("react_nmse_bc", 1.0), ("total_nmse_bc_ego", 1.0),
                          ("total_nmse_bc_others", 1.0)]}
    # E2: within-family tau (size x reactivity x seed variation only)
    res["E2_within_family"] = {}
    for d in DOMAINS:
        for f in FAMILIES:
            s = main_[(main_.domain == d) & (main_.family == f)].reset_index(drop=True)
            res["E2_within_family"][f"{d}/{f}"] = {
                y: tau_within_levels(s[np.isfinite(s[y])].reset_index(drop=True), "mean_rank", y, sg)
                for y, sg in [("react_nmse_bc", 1.0), ("beta", -1.0), ("alpha", -1.0)]}
    # E2b: between-family: family-mean ranks (n=7) per domain
    res["E2_between_family"] = {}
    for d in DOMAINS:
        g = main_[main_.domain == d].groupby("family")[["fact_nmse", "ade_8", "dist_w1", "alpha", "beta",
                                                        "react_nmse_bc"]].mean()
        from scipy import stats
        rr = g[["fact_nmse", "ade_8", "dist_w1"]].rank().mean(1)
        res["E2_between_family"][d] = {"tau_beta": float(stats.kendalltau(rr, -g.beta).statistic),
                                       "tau_alpha": float(stats.kendalltau(rr, -g.alpha).statistic),
                                       "tau_react": float(stats.kendalltau(rr, g.react_nmse_bc).statistic)}
    # E3: family table
    cols = ["fact_nmse", "ade_8", "dist_w1", "alpha", "beta", "react_nmse_bc", "total_nmse_bc_others",
            "total_nmse_bc_ego", "regret", "rank_spearman", "n_params"]
    tab = main_.groupby(["domain", "family"])[cols].agg(["mean", "sem"])
    tab.to_csv(out / "E3_family_table.csv")
    # E4: size scaling (pooled reactivities and seeds)
    sz = main_.groupby(["domain", "family", "size"])[["fact_nmse", "alpha", "beta", "n_params"]].mean()
    sz.to_csv(out / "E4_size.csv")
    from scipy import stats as st
    res["E4_size_spearman"] = {}
    order = {"s": 0, "m": 1, "l": 2}
    for d in DOMAINS:
        s = main_[main_.domain == d]
        x = s["size"].map(order).to_numpy()
        res["E4_size_spearman"][d] = {m: float(st.spearmanr(x, s[m]).statistic) for m in ["fact_nmse", "alpha", "beta"]}
    # E5: reactivity: R share and capture
    rx = main_.groupby(["domain", "reactivity"])[["others_share_R", "alpha", "beta", "react_nmse_bc"]].mean()
    rx.to_csv(out / "E5_reactivity.csv")
    # E6: sensitivity of H1
    res["E6_sensitivity"] = {}
    for d in DOMAINS:
        s = main_[main_.domain == d]
        s1 = s[~s.lr_fallback].reset_index(drop=True)
        s2 = s[~s.family.isin(["rssm", "ebm"])].reset_index(drop=True)
        res["E6_sensitivity"][d] = {
            "no_lr_fallback": tau_ci(s1, "mean_rank", "react_nmse_bc", 1.0, 300, rng),
            "no_rssm_ebm": tau_ci(s2, "mean_rank", "react_nmse_bc", 1.0, 300, rng),
            "no_rssm_ebm_beta": tau_ci(s2, "mean_rank", "beta", -1.0, 300, rng),
            "react_nmse_uncorrected": tau_ci(s.reset_index(drop=True), "mean_rank", "react_nmse", 1.0, 300, rng)}
    # E7: compute
    # run_hours_wall_sum adds up each run's own wall time; runs were packed several per GPU and three queues shared
    # the same GPUs, so it overstates GPU use. GPU occupancy comes from the queue logs (queue_compute).
    res["E7_compute"] = {"n_runs": int(len(df)), "run_hours_wall_sum": float(df.wall_s.sum() / 3600),
                         **queue_compute(a.logs),
                         "train_hours_sum": float(df.train_s.sum() / 3600),
                         "per_family_mean_wall_min": (df.groupby("family").wall_s.mean() / 60).round(1).to_dict()}
    # E8: effect-size grid ground truth and capture
    eff = df[df.in_eff]
    eff.groupby(["domain", "strength_mult"])[["others_share_R"]].mean().to_csv(out / "E8_eff_share.csv")
    eff.groupby(["domain", "family", "strength_mult"])[["alpha", "beta"]].mean().to_csv(out / "E8_eff_capture.csv")
    # E9: spurious-effect part of the total-effect NMSE (see rfid.paper_figs.decomp) vs realism
    from .paper_figs import decomp
    dm = decomp(main_)
    res["E9_spurious_tau"] = {d: tau_ci(dm[dm.domain == d].reset_index(drop=True), "mean_rank", "spurious", 1.0, 300,
                                        rng) for d in DOMAINS}
    # E10: seed-level uncertainty (original seeds + extra seeds)
    if Path(a.extra_runs).exists():
        extra, _ = load_runs(a.extra_runs)
        extra = extra[~extra.diverged & extra.in_main]
        res["E10_seed_n_extra"] = int(len(extra))
        main_all = pd.concat([main_, extra], ignore_index=True)
    else:
        main_all = main_
    res["E10_seeds"] = seed_sensitivity(main_all, 1000, rng)
    (out / "explore.json").write_text(json.dumps(_clean(res), indent=1))
    print(json.dumps(_clean({k: res[k] for k in ["E2_between_family", "E4_size_spearman", "E7_compute"]}), indent=1))
    for d in DOMAINS:
        print(d, {y: {x: (round(v["tau"], 2), [round(c, 2) for c in v["ci"]]) if v["ci"] else round(v["tau"], 2)
                      for x, v in xs.items() if x == "mean_rank"} for y, xs in res["E1_capture_tau"][d].items()})
        print("  E6", {k: round(v["tau"], 2) for k, v in res["E6_sensitivity"][d].items()})


if __name__ == "__main__":
    main()
