import json
import math
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

from rfid.branches import make_branch_set, make_rollout_set
from rfid.core import make_env
from rfid.data import Windows, collect, norm_stats, normalise, cache_path, cached
from rfid.eval import effect_metrics, planning_metrics, w1, model_effects, dist_w1

ROOT = Path(__file__).resolve().parents[1]


class StandIn(nn.Module):
    """Tiny WorldModel following the batch convention: MLP on the flattened context -> next-obs delta, plus optional
    Gaussian sampling noise so the CRN path is exercised."""

    def __init__(self, obs_dim, act_dim, ctx, size="s", sigma=0.0, **kw):
        super().__init__()
        self.C, self.D, self.A, self.sigma = ctx, obs_dim, act_dim, sigma
        self.net = nn.Sequential(nn.Linear(ctx * (obs_dim + act_dim) + act_dim, 64), nn.GELU(), nn.Linear(64, obs_dim))
        self.fitted = False

    def fit_stats(self, d):
        self.fitted = True

    def _pred(self, co, ca, a):
        x = torch.cat([co.flatten(1), ca.flatten(1), a], -1)
        return co[:, -1] + 0.1 * self.net(x)

    def loss(self, batch):
        p = self._pred(batch["ctx_obs"], batch["ctx_act"], batch["act"])
        l = ((p - batch["next_obs"]) ** 2).mean()
        return l, {"mse": float(l.detach())}

    def after_step(self):
        pass

    @torch.no_grad()
    def rollout(self, ctx_obs, ctx_act, plan, n_samples=1, generator=None):
        S = n_samples if self.sigma > 0 else 1
        co, ca = ctx_obs.repeat(S, 1, 1), ctx_act.repeat(S, 1, 1)
        pl = plan.repeat(S, 1, 1)
        out = []
        for h in range(plan.shape[1]):
            nxt = self._pred(co, ca, pl[:, h])
            if self.sigma > 0:
                nxt = nxt + self.sigma * torch.randn(nxt.shape, generator=generator, device=nxt.device)
            out.append(nxt)
            co = torch.cat([co[:, 1:], nxt[:, None]], 1)
            ca = torch.cat([ca[:, 1:], pl[:, h][:, None]], 1)
        return torch.stack(out, 1).view(S, ctx_obs.shape[0], plan.shape[1], -1)


def build_standin(family, obs_dim, act_dim, ctx, size, **kw):
    return StandIn(obs_dim, act_dim, ctx, size, **kw)


# ------------------------------------------------------------------ data
def test_window_convention_matches_env():
    env = make_env("arena", reactivity=1.0, react_delay=1)
    W, T, burn = 4, 30, 5
    d = collect(env, W, T, seed=7, burn_in=burn, keep_state=False)
    assert d["obs"].shape == (W, T, 156) and d["act"].shape == (W, T, 3)
    d2 = collect(env, W, T, seed=7, burn_in=burn)
    assert torch.equal(d["obs"], d2["obs"]) and torch.equal(d["act"], d2["act"])
    win = Windows(d["obs"], d["act"])
    C, K = 4, 3
    w = torch.tensor([0, 1, 2, 3])
    t0 = torch.tensor([0, 5, 10, T - C - K])
    b = win.at(w, t0, C, K)
    for i in range(4):
        wi, ti = int(w[i]), int(t0[i])
        assert torch.equal(b["ctx_obs"][i], d["obs"][wi, ti:ti + C])
        assert torch.equal(b["act"][i], d["act"][wi, ti + C - 1])
        assert torch.equal(b["next_obs"][i], d["obs"][wi, ti + C])
        for t in range(C):
            exp = d["act"][wi, ti + t - 1] if ti + t - 1 >= 0 else torch.zeros(3)
            assert torch.equal(b["ctx_act"][i, t], exp)
        assert torch.equal(b["fut_obs"][i], d["obs"][wi, ti + C:ti + C + K])
        assert torch.equal(b["fut_act"][i], d["act"][wi, ti + C - 1:ti + C + K - 1])
    assert torch.equal(b["fut_obs"][:, 0], b["next_obs"]) and torch.equal(b["fut_act"][:, 0], b["act"])
    # next_obs is the env's output for the logged action: replay world 1 up to obs t and step once
    from rfid.data import design_actions, NOISE_CHUNK
    s = env.reset(W, 7)
    acts = design_actions(env, W, burn + T, 9)
    noise = env.sample_noise(W, min(NOISE_CHUNK, burn + T), 8)
    tt = burn + int(t0[1]) + C - 1
    for t in range(tt):
        s, _ = env.step(s, acts[t], env.noise_at(noise, t))
    assert torch.equal(env.observe(s).flat()[1], b["ctx_obs"][1, -1])
    assert torch.equal(acts[tt][1], b["act"][1])
    s2, _ = env.step(s, acts[tt], env.noise_at(noise, tt))
    assert torch.equal(env.observe(s2).flat()[1], b["next_obs"][1])
    # random sampling stays in range
    bb = win.sample(64, C, K, generator=torch.Generator().manual_seed(0))
    assert bb["fut_obs"].shape == (64, K, 156)


def test_norm_and_cache(tmp_path):
    env = make_env("arena")
    p = cache_path(tmp_path, "arena", {"reactivity": 1}, 0)
    calls = []

    def build():
        calls.append(1)
        return collect(env, 2, 8, 0, 2)
    a, b = cached(p, build), cached(p, build)
    assert len(calls) == 1 and torch.equal(a["obs"], b["obs"])
    st = norm_stats(a["obs"])
    n = normalise(a["obs"], st)
    assert n.reshape(-1, 156).mean(0).abs().max() < 1e-4


# -------------------------------------------------------------- branches
def test_branch_identities():
    env = make_env("arena", reactivity=0.5, react_delay=0)
    b = make_branch_set(env, 8, 3, 2, 6, 4, seed=2)
    assert b["plans"].shape == (8, 3, 6, 3) and b["T"].shape == (8, 3, 6, 156)
    assert torch.allclose(b["D"] + b["R"], b["T"])
    assert b["plans"][:, :, 2:].abs().max() == 0
    assert torch.equal(b["ctx_obs"][:, -1], b["ctx_obs"][:, -1])
    assert b["obj"].shape == (8, 3)


# --------------------------------------------------------------- metrics
def _synthetic(seed=0):
    g = torch.Generator().manual_seed(seed)
    M, Cn, H, F = 6, 5, 4, 10
    D = torch.randn(M, Cn, H, F, generator=g)
    R = torch.randn(M, Cn, H, F, generator=g)
    groups = {"ego": torch.zeros(F, dtype=torch.bool), "others": torch.zeros(F, dtype=torch.bool)}
    groups["ego"][:3] = True
    groups["others"][3:] = True
    return D + R, D, R, groups


def test_metrics_perfect_model():
    T, D, R, groups = _synthetic()
    m = effect_metrics(T.clone(), T, D, R, groups)
    assert m["total_nmse"]["others"] == 0 and m["total_nmse"]["all"] == 0
    assert all(v == 0 for v in m["total_nmse_h"]["ego"])
    assert math.isclose(m["alpha"], 1, abs_tol=1e-6) and math.isclose(m["beta"], 1, abs_tol=1e-6)
    assert m["react_nmse"] < 1e-10


def test_metrics_direct_only_model():
    T, D, R, groups = _synthetic(1)
    m = effect_metrics(D.clone(), T, D, R, groups)
    assert math.isclose(m["alpha"], 1, abs_tol=1e-9) and abs(m["beta"]) < 1e-9
    assert math.isclose(m["react_nmse"], 1, rel_tol=1e-9)
    # zero model: nmse 1
    z = effect_metrics(torch.zeros_like(T), T, D, R, groups)
    assert math.isclose(z["total_nmse"]["others"], 1, rel_tol=1e-9)


def test_metrics_ignore_static_and_constant_features():
    T, D, R, groups = _synthetic(2)
    F = T.shape[-1]
    pad = torch.zeros(*T.shape[:-1], 3)
    T2, D2, R2 = (torch.cat([x, pad], -1) for x in (T, D, R))
    e2 = torch.cat([T, torch.randn(*T.shape[:-1], 3)], -1)      # garbage on static / zero-effect features
    g2 = {k: torch.cat([v, torch.zeros(3, dtype=torch.bool)]) for k, v in groups.items()}
    g2["static"] = torch.zeros(F + 3, dtype=torch.bool)
    g2["static"][F:F + 2] = True
    g2["global"] = torch.zeros(F + 3, dtype=torch.bool)
    g2["global"][F + 2] = True                                   # group with zero true effect -> not reported
    m = effect_metrics(e2, T2, D2, R2, g2)
    assert m["total_nmse"]["all"] < 1e-12 and "static" not in m["total_nmse"] and "global" not in m["total_nmse"]
    assert m["n_effect_features"] == F
    # a domain without an "others" group: no capture metrics, no crash
    m = effect_metrics(T, T, D, R, {"ego": groups["ego"]})
    assert "alpha" not in m and m["total_nmse"]["ego"] == 0


def test_planning_metrics_and_w1():
    true = torch.tensor([[1.0, 2.0, 3.0], [3.0, 1.0, 2.0]])
    p = planning_metrics(true.clone(), true)
    assert p["regret"] == 0 and math.isclose(p["rank_spearman"], 1, abs_tol=1e-9)
    p = planning_metrics(-true, true)
    assert math.isclose(p["rank_spearman"], -1, abs_tol=1e-9) and math.isclose(p["regret"], 1)
    x = torch.randn(1000)
    assert w1(x, x) == 0 and math.isclose(w1(x, x + 0.5), 0.5, rel_tol=1e-6)


def test_model_effects_crn_and_dist():
    env = make_env("arena", reactivity=1.0)
    b = make_branch_set(env, 6, 3, 2, 5, 2, seed=0)
    r = make_rollout_set(env, 6, 8, 2, seed=0)
    D = env.obs_dim
    stats = {"obs_mean": torch.zeros(D), "obs_std": torch.ones(D)}
    torch.manual_seed(0)
    model = StandIn(D, 3, 2, sigma=0.5)
    # with identical plans the CRN effect is exactly zero despite sampling noise
    bz = dict(b, plans=b["null_plan"][:, None].repeat(1, 3, 1, 1))
    e, obj = model_effects(model, bz, stats, env, n_samples=4, seed=3, chunk=4)
    assert e.abs().max() == 0 and obj.shape == (6, 3)
    d = dist_w1(model, r, env, stats, n_samples=2)
    assert set(d["dist_w1_per_stat"]) == {"speed", "nn_dist", "energy_change", "node_dist"}
    assert math.isfinite(d["dist_w1"])


# ------------------------------------------------------------- end to end
def test_run_smoke(tmp_path):
    from rfid.run import main
    out = tmp_path / "run.json"
    argv = ["--domain", "arena", "--dials", "reactivity=1,react_delay=1", "--family", "standin", "--size", "s",
            "--ctx", "4", "--seed", "0", "--steps", "60", "--batch", "64", "--out", str(out), "--device", "cpu",
            "--worlds", "16", "--log-steps", "40", "--val-worlds", "4", "--test-worlds", "8", "--eval-states", "16",
            "--n-cand", "4", "--horizon", "8", "--realism-states", "16", "--realism-h", "12", "--test-windows", "128",
            "--val-windows", "128", "--samples", "2", "--cache-dir", str(tmp_path / "cache"),
            "--model-kw", '{"sigma": 0.01}', "--fut-k", "2"]
    t = time.time()
    res = main(argv, build_fn=build_standin)
    assert time.time() - t < 60
    j = json.loads(out.read_text())
    assert set(j) >= {"config", "dataset", "train", "metrics", "timing", "n_params"}
    for k in ("fact_nmse", "ade_8", "dist_w1", "total_nmse", "alpha", "beta", "react_nmse", "rank_spearman", "regret"):
        assert k in j["metrics"], k
    assert j["dataset"]["effect_shares"]["others"]["share_R"] > 0
    assert j["train"]["selected_step"] > 0 and not j["dataset"]["cache_hit"]
    # second run hits the cache
    res2 = main(argv, build_fn=build_standin)
    assert res2["dataset"]["cache_hit"]


def test_queue_dry_run(tmp_path):
    jobs = tmp_path / "jobs.txt"
    done = tmp_path / "done.json"
    done.write_text("{}")
    jobs.write_text(f"--domain arena --out {done}\n# comment\n--domain arena --seed 1 --out {tmp_path / 'b.json'}\n")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "rfid_queue.py"), "--jobs", str(jobs), "--gpus", "2",
                        "--per-gpu", "3", "--log-dir", str(tmp_path / "logs"), "--dry-run"],
                       capture_output=True, text=True, cwd=ROOT, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "skip" in r.stdout and "b.json" in r.stdout and "1 to run" in r.stdout


def test_rollouts_hold_static_features():
    import pytest  # noqa: F401
    from rfid.models import FAMILIES, build
    torch.manual_seed(0)
    D, A, C, B, H = 12, 3, 4, 5, 6
    mask = torch.zeros(D, dtype=torch.bool)
    mask[[2, 7, 8, 11]] = True
    for fam in FAMILIES:
        m = build(fam, D, A, C, "s")
        m.fit_stats(torch.randn(256, D))
        m.set_static_mask(mask)
        m.eval()
        ctx = torch.randn(B, C, D)
        r = m.rollout(ctx, torch.rand(B, C, A), torch.rand(B, H, A), 3, torch.Generator().manual_seed(1))
        assert r.shape[1:] == (B, H, D), fam
        ref = ctx[:, -1, mask][None, :, None].expand(r.shape[0], B, H, int(mask.sum()))
        assert torch.equal(r[..., mask], ref), fam
        assert not torch.equal(r[..., ~mask], ctx[:, -1, ~mask][None, :, None].expand_as(r[..., ~mask])), fam
