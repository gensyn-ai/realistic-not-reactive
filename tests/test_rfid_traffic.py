import math
import time

import torch

from rfid.core import make_env
from rfid.envs.traffic import F_DYN, make


def _burn(env, B=64, T=60, seed=0):
    s = env.reset(B, seed)
    nz = env.sample_noise(B, T, seed + 1)
    g = torch.Generator().manual_seed(seed + 2)
    for t in range(T):
        s, _ = env.step(s, env.design_action(torch.rand(B, 2, generator=g)), env.noise_at(nz, t))
    return s


def _branches(env, s, plan, H, seed=11):
    """Null, factual and frozen rollouts (B, H, D) from state s with shared noise; plan (B, P, 2), null afterwards."""
    B, P = s.batch, plan.shape[1]
    nz = env.sample_noise(B, H, seed)
    null = env.null_action(B)

    def roll(acts, rec=None):
        x, out, oa = s.clone(), [], []
        for h in range(H):
            x, info = env.step(x, acts(h), env.noise_at(nz, h), None if rec is None else rec[h])
            out.append(env.observe(x).flat())
            oa.append(info["others_action"])
        return torch.stack(out, 1), oa

    N, oaN = roll(lambda h: null)
    F, _ = roll(lambda h: plan[:, h] if h < P else null)
    Z, _ = roll(lambda h: plan[:, h] if h < P else null, oaN)
    return N, F, Z


def _rand_plan(env, B, P, seed=5):
    return env.design_action(torch.rand(B, P, 2, generator=torch.Generator().manual_seed(seed)))


def test_protocol_shapes():
    env = make_env("traffic")
    s = env.reset(4, 0)
    o = env.observe(s)
    assert o.ent.shape == (4, 24, F_DYN) and o.glob.shape == (4, 0)
    assert o.flat().shape == (4, env.obs_dim)
    assert set(env.groups) == {"ego", "others", "static"} and int(env.groups["static"].sum()) == 24 * 3
    assert int(env.groups["ego"].sum()) == F_DYN
    assert env.act_dim == 2 and torch.equal(env.null_action(3), torch.zeros(3, 2))
    assert torch.allclose(env.design_action(torch.tensor([[0.0, 1.0]])), torch.tensor([[-1.0, 1.0]]))
    s2 = s.repeat_interleave(3)
    assert s2.batch == 12 and torch.equal(s2.x[3], s.x[1])
    nz = env.noise_repeat(env.sample_noise(4, 5, 1), 3)
    assert nz["eps_acc"].shape == (5, 12, 24)


def test_step_is_deterministic():
    env = make()
    s = _burn(env, B=16, T=20)
    nz = env.sample_noise(16, 1, 3)
    a = env.design_action(torch.rand(16, 2))
    s1, i1 = env.step(s, a, env.noise_at(nz, 0))
    s2, i2 = env.step(s.clone(), a.clone(), env.noise_at(nz, 0))
    for f in ("x", "v", "lane", "acc", "cool", "slow_t", "hist"):
        assert torch.equal(getattr(s1, f), getattr(s2, f))
    assert torch.equal(i1["others_action"], i2["others_action"])
    # replaying the recorded decisions reproduces the step exactly
    s3, _ = env.step(s, a, env.noise_at(nz, 0), others_action=i1["others_action"])
    assert torch.equal(s3.x, s1.x) and torch.equal(s3.v, s1.v)


def test_null_branch_equals_factual_with_null_plan():
    env = make()
    s = _burn(env)
    N, F, Z = _branches(env, s, env.null_action(s.batch)[:, None].expand(-1, 8, -1), H=12)
    assert torch.equal(N, F) and torch.equal(N, Z)


def test_reactivity_zero_frozen_equals_factual_and_no_reaction():
    env = make(reactivity=0.0)
    s = _burn(env)
    N, F, Z = _branches(env, s, _rand_plan(env, s.batch, 12), H=16)
    assert torch.equal(F, Z)
    o = env.groups["others"]
    R = (F - N) - (Z - N)
    assert R[..., o].abs().max() == 0
    assert (F - N)[..., env.groups["ego"]].abs().max() > 0
    # direct effect on others is purely physical occupancy (the gap feature), and it exists
    D = (Z - N)[..., o].reshape(*Z.shape[:2], -1, F_DYN)
    assert D[..., :5].abs().max() == 0 and D[..., 5].abs().max() > 0


def test_reaction_nonzero_and_grows_with_reactivity():
    shares = []
    for r in (0.25, 1.0):
        env = make(reactivity=r)
        s = _burn(env)
        N, F, Z = _branches(env, s, _rand_plan(env, s.batch, 12), H=16)
        o = env.groups["others"]
        R2 = ((F - Z)[..., o]).pow(2).sum()
        D2 = ((Z - N)[..., o]).pow(2).sum()
        assert R2 > 0
        shares.append(float(R2 / (R2 + D2)))
    assert shares[1] > shares[0]


def test_braking_makes_followers_brake():
    env = make()
    s = _burn(env, B=128)
    B = s.batch
    plan = torch.tensor([-1.0, 0.0]).expand(B, 4, 2)
    N, F, Z = _branches(env, s, plan, H=8)
    # follower directly behind the ego in its lane at the branch point
    dx = torch.remainder(s.x[:, :1] - s.x, env.L)
    m = s.lane == s.lane[:, :1]
    m[:, 0] = False
    d, f = torch.where(m, dx, 1e9).min(1)
    close = d < 30
    vF = F.reshape(B, 8, -1, F_DYN)[..., 3]
    vZ = Z.reshape(B, 8, -1, F_DYN)[..., 3]
    react = (vF - vZ).gather(2, f[:, None, None].expand(-1, 8, 1))[:, :, 0]
    assert close.sum() > 10
    assert react[close, -1].mean() < -0.01   # followers slow down relative to the frozen branch


def test_react_delay_shifts_onset():
    for k in (0, 2, 4):
        env = make(react_delay=k)
        s = _burn(env)
        N, F, Z = _branches(env, s, _rand_plan(env, s.batch, 10), H=10)
        R = (F - Z)[..., env.groups["others"]].abs().amax((0, 2))
        assert (R[: k + 1] == 0).all(), (k, R)
        assert R[k + 1] > 0, (k, R)


def test_no_nans_long_run():
    env = make()
    B, T = 256, 500
    s = env.reset(B, 0)
    nz = env.sample_noise(B, T, 1)
    g = torch.Generator().manual_seed(2)
    for t in range(T):
        s, info = env.step(s, env.design_action(torch.rand(B, 2, generator=g)), env.noise_at(nz, t))
    o = env.observe(s).flat()
    assert torch.isfinite(o).all() and torch.isfinite(s.v).all()
    assert (s.x >= 0).all() and (s.x < env.L).all()
    assert (s.v >= 0).all() and (s.v <= env.cfg.v_max).all()
    assert s.lane.min() >= 0 and s.lane.max() <= 2
    assert s.v[:, 1:].mean() > 3.0     # no global deadlock


def test_ring_wrap():
    env = make(p_slow=0.0)
    s = env.reset(2, 0)
    L = env.L
    # rotate the whole ring so that vehicle 1 sits 1 m before the seam (gaps unchanged)
    s.x = torch.remainder(s.x + (L - 1.0 - s.x[:, 1:2]), L)
    s.x[:, 1] = L - 1.0
    s.v[:, 1] = 10.0
    nz = env.sample_noise(2, 1, 0)
    nz["eps_acc"].zero_()
    s2, info = env.step(s, env.null_action(2), env.noise_at(nz, 0))
    a = info["others_action"][:, 0, 0]
    v_new = (10.0 + env.cfg.dt * a).clamp(0, env.cfg.v_max)
    expect = torch.remainder(L - 1.0 + 0.5 * env.cfg.dt * (10.0 + v_new), L)
    assert (s2.x[:, 1] < 10).all()
    assert torch.allclose(s2.x[:, 1], expect, atol=1e-4)
    # observation angle is continuous across the seam
    o1 = env.observe(s).ent[:, 1, :2]
    o2 = env.observe(s2).ent[:, 1, :2]
    assert ((o1 - o2).norm(dim=-1) < 2 * math.pi * 6 / L).all()
    # gaps measured across the seam
    s3 = env.reset(1, 0)
    s3.lane[:] = torch.arange(24) % 3
    s3.lane[0, 0], s3.lane[0, 3] = 0, 0
    s3.x[0, 0], s3.x[0, 3] = L - 2.0, 10.0
    others0 = (s3.lane[0] == 0).nonzero().flatten()
    for j in others0.tolist():
        if j not in (0, 3):
            s3.x[0, j] = 100.0 + j
    gap = env.observe(s3).ent[0, 0, 5] * 50
    assert abs(float(gap) - (12.0 - env.cfg.veh_len)) < 1e-3


def test_objective_and_realism_stats():
    env = make()
    s = _burn(env, B=32, T=30)
    traj = []
    nz = env.sample_noise(32, 20, 9)
    for t in range(20):
        s, _ = env.step(s, env.null_action(32), env.noise_at(nz, t))
        traj.append(env.observe(s).flat())
    traj = torch.stack(traj, 1)
    j = env.objective(traj, torch.zeros(32, 20, 2))
    assert j.shape == (32,) and torch.isfinite(j).all()
    st = env.realism_stats(traj)
    assert set(st) == {"speed", "headway", "accel", "lane_change", "near_collision"}
    for v in st.values():
        assert v.dim() == 1 and torch.isfinite(v).all() and v.numel() > 0


def test_throughput_report():
    env = make()
    B = 4096
    s = env.reset(B, 0)
    nz = env.sample_noise(B, 12, 1)
    a = env.null_action(B)
    s, _ = env.step(s, a, env.noise_at(nz, 0))
    t0 = time.time()
    for t in range(1, 11):
        s, _ = env.step(s, a, env.noise_at(nz, t))
    sps = 10 / (time.time() - t0)
    print(f"traffic B=4096: {sps:.1f} steps/s, {sps * B:.0f} world-steps/s")
    assert sps > 1.0
