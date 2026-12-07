"""Analysis code (rfid/analyze.py) on synthetic run tables with known answers."""
import json
import math

import numpy as np
import pandas as pd

from rfid import analyze as A


def _table(rows):
    df = pd.DataFrame(rows)
    df["diverged"] = False
    for c in A.REALISM + ["react_nmse_bc", "alpha", "beta", "total_nmse_bc_others", "regret", "rank_spearman",
                          "h2_nmse_Rdom", "h2_nmse_Ddom"]:
        if c not in df:
            df[c] = 1.0
    df["h2_n_Rdom"] = df["h2_n_Ddom"] = 8
    return A.grid_flags(df)


def _main_rows(fn, seeds=(0, 1, 2)):
    rows = []
    for d in A.DOMAINS:
        for f in A.FAMILIES:
            for z in "sml":
                for r in A.MAIN_REACT:
                    for s in seeds:
                        rows.append(dict(domain=d, family=f, size=z, ctx=4, reactivity=r, delay=2, strength_mult=1.0,
                                         seed=s, **fn(d, f, z, r, s)))
    return rows


def test_h1_perfect_prediction_gives_tau_one_and_stop_rule():
    rng = np.random.default_rng(0)

    def fn(d, f, z, r, s):
        q = rng.uniform(0.1, 1.0)
        # react depends monotonically on realism but on a different scale per reactivity level: within-level ranks
        # must make this irrelevant
        return dict(fact_nmse=q, ade_8=2 * q, dist_w1=q ** 2, react_nmse_bc=100 * r * q)
    df = _table(_main_rows(fn))
    res = A.h1(df, B=50, rng=rng)
    for d in A.DOMAINS:
        assert math.isclose(res["primary"][d]["mean_rank"]["tau"], 1.0, abs_tol=1e-9)
        assert math.isclose(res["primary"][d]["fact_nmse"]["tau"], 1.0, abs_tol=1e-9)
    assert res["decision"]["verdict"] == "not supported"
    assert res["decision"]["stop_rule_triggered"]


def test_h1_independent_metrics_supported():
    rng = np.random.default_rng(1)
    df = _table(_main_rows(lambda *a: dict(fact_nmse=rng.random(), ade_8=rng.random(), dist_w1=rng.random(),
                                           react_nmse_bc=rng.random())))
    res = A.h1(df, B=100, rng=rng)
    for d in A.DOMAINS:
        p = res["primary"][d]["mean_rank"]
        assert abs(p["tau"]) < 0.2 and p["ci"][0] < p["tau"] < p["ci"][1]
    assert res["decision"]["verdict"] == "supported" and not res["decision"]["stop_rule_triggered"]


def test_h3_recovers_interaction():
    rng = np.random.default_rng(2)
    fam_eff = {"det": 0.0, "jepa": 0.3, "rssm": -0.2, "ar": 0.1}
    rows = []
    for d in A.DOMAINS:
        for f in A.MECH_FAMILIES:
            for c in A.CTXS:
                for k in A.DELAYS:
                    for s in range(3):
                        lc, dl = math.log(c) - math.log(4), k - 2
                        y = 1 + fam_eff[f] + 0.05 * s - 0.3 * lc - 0.05 * lc * dl + 0.1 * dl + rng.normal(0, 0.01)
                        rows.append(dict(domain=d, family=f, size="m", ctx=c, reactivity=1.0, delay=k,
                                         strength_mult=1.0, seed=s, react_nmse_bc=y))
    res = A.h3(_table(rows), B=100, rng=rng)
    for d in A.DOMAINS + ["pooled"]:
        co = res["fits"][d]["coef"]
        assert abs(co["log_ctx"]["est"] + 0.3) < 0.02
        assert abs(co["log_ctx:delay"]["est"] + 0.05) < 0.01
        assert co["log_ctx:delay"]["ci_hc1"][1] < 0
    assert "benefit grows with delay" in res["decision"]["verdicts"]["pooled"]


def test_h4_adjusted_difference_and_generative():
    rng = np.random.default_rng(3)

    def fn(d, f, z, r, s):
        fact = rng.uniform(0.2, 0.6)
        beta = {"jepa": 0.5, "jepa_idm": 0.4, "det": 0.5, "ar": 0.5, "diff": 0.3, "ebm": 0.5, "rssm": 0.5}[f]
        # factual error lowers beta; jepa_idm's raw gap is confounded by fact but the adjusted gap is -0.1
        return dict(fact_nmse=fact, beta=beta - 0.5 * fact + rng.normal(0, 0.005))
    res = A.h4(_table(_main_rows(fn)), B=200, rng=rng)
    c = res["jepa_idm_vs_jepa"]["pooled"]["adjusted"]["coef"]["diff_at_equal_fact"]
    assert abs(c["est"] + 0.1) < 0.01 and c["ci_hc1"][1] < 0
    assert res["decision"]["jepa_idm_vs_jepa"].startswith("supported")
    assert res["decision"]["generative_vs_det"]["diff"].startswith("differs")
    assert res["decision"]["generative_vs_det"]["ar"] == "no clear difference"


def test_h5_crossing():
    m = [0.1, 0.25, 0.5, 1.0, 2.0]
    thr, how = A.crossing(m, [0.0, 0.1, 0.3, 0.4, 0.4])  # half max = 0.2, between 0.25 and 0.5
    assert how == "interpolated" and 0.25 < thr < 0.5
    assert math.isclose(thr, math.exp((math.log(0.25) + math.log(0.5)) / 2), rel_tol=1e-9)
    assert A.crossing(m, [0.4] * 5)[0] is None
    assert A.crossing(m, [0.0] * 5)[1].startswith("max beta")


def test_h2_sign_tests():
    df = _table(_main_rows(lambda *a: dict(alpha=0.8, beta=0.2, h2_nmse_Rdom=2.0, h2_nmse_Ddom=0.5)))
    res = A.h2(df)
    for d in A.DOMAINS:
        assert res["per_domain"][d]["verdict"] == "supported (both parts)"


def _fake_json(domain, family, size, ctx, r, k, e, seed, fact=0.3, val=0.4):
    es = round(A.BASE_STRENGTH[domain] * e, 4)
    return {"config": {"domain": domain, "family": family, "size": size, "ctx": ctx, "seed": seed,
                       "dials": {"reactivity": r, "react_delay": k, "ego_strength": es}},
            "dataset": {"effect_shares_h": {"others": {"rms_T": [1, 1, 1, 1], "rms_R": [0, 0.2, 0.9, 1]}}},
            "train": {"selected_val_loss": val, "nonfinite_steps": 0},
            "metrics": {"fact_nmse": fact, "ade_8": 0.5, "dist_w1": 0.2, "react_nmse_bc": 1.1, "alpha": 0.5,
                        "beta": 0.2, "total_nmse_bc": {"others": 0.9}, "total_nmse_h_bc": {"others": [0.1, 0.2, 1, 2]},
                        "regret": 0.3, "rank_spearman": 0.4},
            "n_params": 1000, "timing": {"train_s": 10.0, "eval_s": 1.0}}


def test_end_to_end_partial_grid(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "out"
    runs.mkdir()
    t = "arena__det__m__c4__r1.0__k2__e1.0__s0"
    (runs / f"{t}.json").write_text(json.dumps(_fake_json("arena", "det", "m", 4, 1.0, 2, 1.0, 0)))
    bad = _fake_json("market", "jepa_idm", "s", 4, 0.5, 2, 1.0, 1, fact=float("nan"), val=float("nan"))
    (runs / "market__jepa_idm__s__c4__r0.5__k2__e1.0__s1.json").write_text(json.dumps(bad))
    wrong = _fake_json("traffic", "ar", "m", 4, 1.0, 2, 1.0, 0)
    wrong["config"]["dials"]["react_delay"] = 4
    (runs / "traffic__ar__m__c4__r1.0__k2__e1.0__s0.json").write_text(json.dumps(wrong))
    (runs / "traffic__ar__m__c4__r1.0__k2__e1.0__s1.json").write_text("{trunc")
    r = A.run(runs, out, B=20, seeds="0,1,2", verbose=False)
    df = r["df"]
    assert len(df) == 3 and df.diverged.sum() == 1
    row = df[df.tag == t].iloc[0]
    assert row.family == "det" and row.in_main and row.in_mech and row.in_eff
    assert row.h2_n_Rdom == 2 and row.h2_n_Ddom == 2 and math.isclose(row.h2_nmse_Rdom - row.h2_nmse_Ddom, 1.35)
    assert any("config mismatch" in i for i in r["completeness"]["load_issues"])
    assert any("unreadable" in i for i in r["completeness"]["load_issues"])
    assert not r["completeness"]["complete"]
    for f in ("runs.csv", "h1.json", "h2.json", "h3.json", "h4.json", "h5.json", "summary.md"):
        assert (out / f).exists()
    assert "undetermined" in r["h1"]["decision"]["verdict"]


def test_queue_compute_union_of_windows():
    from rfid import explore as E
    log = ("[queue] 10 jobs, 0 skip (output exists), 10 to run on 4 device(s) x 2 slots\n"
           "[queue] 22:02:00 done 0 failed 0 running 8 pending 2 | elapsed 2.0 min, avg job nan min\n"
           "[queue] 23:00:00 done 10 failed 0 running 0 pending 0 | elapsed 60.0 min, avg job 5 min\n")
    w = E.queue_window(log)
    assert w == (22 * 60, 23 * 60, 4)
    # a second queue on the same devices, overlapping and running past midnight (start clock after the rollover)
    log2 = log.replace("22:02:00", "22:32:00").replace("23:00:00", "00:30:00").replace("elapsed 60.0", "elapsed 120.0")
    w2 = E.queue_window(log2)
    assert w2 == (22 * 60 + 30, 22 * 60 + 150, 4)
    assert math.isclose(E.occupied_gpu_hours([w, w2]), 2.5 * 4)          # union 22:00-00:30, not 1 + 2 hours
    early = log.replace("22:02:00", "05:02:00").replace("23:00:00", "06:00:00")
    assert E.queue_window(early)[0] == (24 + 5) * 60                     # before noon -> next day
    assert math.isclose(E.occupied_gpu_hours([w, E.queue_window(early)]), 2 * 4)  # disjoint windows add
