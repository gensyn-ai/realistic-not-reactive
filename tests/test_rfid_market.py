"""CPU tests for the market domain (rfid/envs/market.py)."""
import time

import pytest
import torch

from rfid.envs.market import OBS_DIM, make

B, H, P = 64, 24, 5


def burn(env, batch=B, steps=40, seed=0, design=True):
    s = env.reset(batch, seed)
    n = env.sample_noise(batch, steps, seed + 100)
    g = torch.Generator().manual_seed(seed + 7)
    for t in range(steps):
        u = torch.rand(batch, 1, generator=g)
        a = env.design_action(u) if design else env.null_action(batch)
        s, _ = env.step(s, a, env.noise_at(n, t))
    return s


def roll(env, s, noise, acts, override=None):
    x = s.clone()
    obs, rec = [], []
    for h in range(acts.shape[1]):
        x, info = env.step(x, acts[:, h], env.noise_at(noise, h), None if override is None else override[h])
        obs.append(env.observe(x).flat())
        rec.append(info["others_action"])
    return torch.stack(obs, 1), rec, x


def branches(env, s, noise, plan):
    """Null, factual, frozen trajectories (B, H, D) from state s under shared noise."""
    null = torch.zeros_like(plan)
    N, rec, _ = roll(env, s, noise, null)
    F, _, _ = roll(env, s, noise, plan)
    Z, _, _ = roll(env, s, noise, plan, override=rec)
    return N, F, Z


def plan_buy(a=1.0, batch=B, horizon=H, p=P):
    plan = torch.zeros(batch, horizon, 1)
    plan[:, :p] = a
    return plan


def r_share(N, F, Z):
    T, D = F - N, Z - N
    R = T - D
    return (R ** 2).sum() / ((D ** 2).sum() + (R ** 2).sum())


def test_shapes_groups():
    env = make()
    s = env.reset(4, 0)
    o = env.observe(s)
    assert o.ent.shape == (4, 0, 0) and o.flat().shape == (4, OBS_DIM)
    g = env.groups
    assert set(g) == {"ego", "others", "global"}
    tot = sum(m.long() for m in g.values())
    assert bool((tot == 1).all())
    _, info = env.step(s, env.null_action(4), env.noise_at(env.sample_noise(4, 1, 0), 0))
    assert info["others_action"].shape == (4, env.cfg.n_others_action)


def test_determinism():
    env = make()
    s1, s2 = burn(env, seed=1), burn(env, seed=1)
    noise = env.sample_noise(B, H, 5)
    plan = env.design_action(torch.rand(B, H, 1, generator=torch.Generator().manual_seed(2)))
    o1, r1, x1 = roll(env, s1, noise, plan)
    o2, r2, x2 = roll(env, s2, noise, plan)
    assert torch.equal(o1, o2)
    assert all(torch.equal(a, b) for a, b in zip(r1, r2))
    assert torch.equal(x1.book, x2.book) and torch.equal(x1.cash, x2.cash)
    # repeat_interleave / noise_repeat consistency
    sr = s1.repeat_interleave(2)
    o3, _, _ = roll(env, sr, env.noise_repeat(noise, 2), plan.repeat_interleave(2, 0))
    assert torch.equal(o3[::2], o1)


def test_null_equals_factual_null_and_override_identity():
    env = make()
    s = burn(env)
    noise = env.sample_noise(B, H, 3)
    null = torch.zeros(B, H, 1)
    N, rec, _ = roll(env, s, noise, null)
    F0, _, _ = roll(env, s, noise, null)
    assert torch.equal(N, F0)
    # frozen branch of the null plan == null branch; overriding with a branch's own decisions reproduces it
    Z0, _, _ = roll(env, s, noise, null, override=rec)
    assert torch.equal(Z0, N)
    plan = plan_buy()
    F, recF, _ = roll(env, s, noise, plan)
    F2, _, _ = roll(env, s, noise, plan, override=recF)
    assert torch.equal(F, F2)


@pytest.mark.parametrize("react", [0.0, 1.0])
def test_decomposition_and_nonzero_effects(react):
    env = make(reactivity=react)
    s = burn(env)
    N, F, Z = branches(env, s, env.sample_noise(B, H, 4), plan_buy())
    T, D = F - N, Z - N
    R = T - D
    assert torch.allclose(D + R, T, atol=1e-4)
    oth = env.groups["others"]
    assert D[..., oth].abs().max() > 0.1          # direct effect on others' observables (depth consumed)
    assert R[..., oth].abs().max() > 0.1          # reaction (incl. MM re-centring, which exists at reactivity 0)
    assert R[:, 0].abs().max() == 0               # step-0 decisions come from the shared branch state


def test_reaction_share_increases_with_reactivity():
    shares = []
    base = make()
    s = burn(base, batch=256)
    noise = base.sample_noise(256, H, 6)
    for r in [0.0, 0.5, 1.0]:
        env = make(reactivity=r)
        shares.append(float(r_share(*branches(env, s, noise, plan_buy(batch=256)))))
    assert shares[0] < shares[1] < shares[2], shares
    assert 0.2 < shares[0] and shares[2] < 0.95, shares


@pytest.mark.parametrize("delay", [0, 2, 4])
def test_react_delay_shifts_reactivity_part_onset(delay):
    """R(reactivity=1) - R(reactivity=0) is exactly 0 for the first delay+1 observations, nonzero right after.

    Exactness needs a branch state with no pending ego-caused information (null-ego burn-in)."""
    base = make(react_delay=delay)
    s = burn(base, design=False)
    noise = base.sample_noise(B, H, 8)
    Rs = []
    for r in [0.0, 1.0]:
        N, F, Z = branches(make(reactivity=r, react_delay=delay), s, noise, plan_buy())
        Rs.append(F - Z)
    diff = (Rs[1] - Rs[0]).abs().flatten(2).amax(-1).amax(0)          # (H,)
    assert diff[:delay + 1].max() == 0
    assert diff[delay + 1] > 0


def test_long_run_finite_nonnegative_depth():
    env = make()
    b, steps = 256, 500
    s = env.reset(b, 11)
    noise = env.sample_noise(b, steps, 12)
    g = torch.Generator().manual_seed(13)
    for t in range(steps):
        s, _ = env.step(s, env.design_action(torch.rand(b, 1, generator=g)), env.noise_at(noise, t))
        assert (s.book >= 0).all()
        if t % 50 == 0:
            o = env.observe(s).flat()
            assert torch.isfinite(o).all()
    assert torch.isfinite(env.observe(s).flat()).all()
    assert torch.isfinite(s.book).all() and torch.isfinite(s.sig).all()


def test_objective_matches_wealth_change():
    env = make()
    s = burn(env)
    noise = env.sample_noise(B, H, 9)
    plan = env.design_action(torch.rand(B, H, 1, generator=torch.Generator().manual_seed(3)))
    plan[:, 10:] = 0
    obs, _, x = roll(env, s, noise, plan)
    J = env.objective(obs, plan)
    mid0, midH = s.mid, x.mid
    wealth = (x.cash + x.inv * midH) - (s.cash + s.inv * mid0) - s.inv * (midH - mid0)
    assert torch.allclose(J, wealth, atol=1e-2, rtol=1e-4)
    st = env.realism_stats(obs)
    assert set(st) == {"ret", "absret_lag1", "spread", "sign_lag1", "touch_depth"}
    assert all(v.dim() == 1 and torch.isfinite(v).all() for v in st.values())


def test_throughput_report():
    env = make()
    b, steps = 4096, 30
    s = env.reset(b, 0)
    noise = env.sample_noise(b, steps, 1)
    a = env.design_action(torch.rand(b, 1))
    s, _ = env.step(s, a, env.noise_at(noise, 0))
    t0 = time.perf_counter()
    for t in range(1, steps):
        s, _ = env.step(s, a, env.noise_at(noise, t))
    dt = time.perf_counter() - t0
    print(f"\nmarket step throughput B={b}: {(steps - 1) / dt:.1f} steps/s = {(steps - 1) * b / dt:.3g} world-steps/s")
