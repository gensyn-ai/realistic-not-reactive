import torch

from rfid.branches import make_branch_set
from rfid.core import Obs, make_env


def _roll(env, s, acts, noise, others=None):
    out, rec = [], []
    for t in range(acts.shape[0]):
        s, info = env.step(s, acts[t], env.noise_at(noise, t), None if others is None else others[t])
        out.append(env.observe(s).flat())
        rec.append(info["others_action"])
    return torch.stack(out), rec


def _acts(env, B, T, seed):
    g = torch.Generator().manual_seed(seed)
    return env.design_action(torch.rand(T, B, env.act_dim, generator=g))


def test_protocol_and_obs():
    env = make_env("arena", reactivity=1.0, react_delay=2)
    s = env.reset(5, 0)
    o = env.observe(s)
    assert isinstance(o, Obs)
    assert o.ent.shape == (5, 16, 5) and o.glob.shape == (5, 12) and o.ent_static.shape == (5, 16, 4)
    assert o.flat().shape == (5, env.obs_dim) == (5, 156)
    assert set(env.groups) == {"ego", "others", "global", "static"}
    sizes = {k: int(v.sum()) for k, v in env.groups.items()}
    assert sizes == {"ego": 5, "others": 75, "global": 4, "static": 8 + 64}
    assert sum(sizes.values()) == 156 and int(sum(v.long() for v in env.groups.values()).max()) == 1
    # static features are constant over time
    s2, _ = env.step(s, env.design_action(torch.rand(5, 3)), env.noise_at(env.sample_noise(5, 1, 0), 0))
    m = env.groups["static"]
    assert torch.equal(env.observe(s2).flat()[:, m], o.flat()[:, m])
    assert env.null_action(5).abs().sum() == 0
    traj = torch.stack([o.flat()] * 3, 1)
    st = env.realism_stats(traj, static=env.static_info(s))
    assert set(st) == {"speed", "nn_dist", "energy_change", "node_dist"}
    st2 = env.realism_stats(traj)   # node positions read from the flat obs
    assert torch.allclose(st2["node_dist"], st["node_dist"], atol=1e-5)
    assert env.objective(traj, None).shape == (5,)


def test_determinism_and_null():
    env = make_env("arena", reactivity=1.0, react_delay=1)
    s = env.reset(6, 3)
    noise = env.sample_noise(6, 10, 4)
    a = _acts(env, 6, 10, 5)
    x1, _ = _roll(env, s.clone(), a, noise)
    x2, _ = _roll(env, env.reset(6, 3), a, env.sample_noise(6, 10, 4))
    assert torch.equal(x1, x2)
    # N and F(null) identical; frozen with own record == factual
    null = torch.zeros_like(a)
    n1, rec = _roll(env, s.clone(), null, noise)
    n2, _ = _roll(env, s.clone(), null, noise, others=rec)
    assert torch.equal(n1, n2)


def test_frozen_with_own_record_equals_factual():
    for r in (0.0, 1.0):
        env = make_env("arena", reactivity=r, react_delay=2)
        s = env.reset(8, 1)
        noise = env.sample_noise(8, 12, 2)
        a = _acts(env, 8, 12, 3)
        f, rec_f = _roll(env, s.clone(), a, noise)
        z, _ = _roll(env, s.clone(), a, noise, others=rec_f)
        assert torch.equal(f, z)
        assert rec_f[0].shape == (8, 15, 2)


def _shares(r, k=0):
    env = make_env("arena", reactivity=r, react_delay=k)
    b = make_branch_set(env, 32, 4, 4, 10, 2, seed=0)
    assert torch.allclose(b["D"] + b["R"], b["T"])
    m = env.groups["others"]
    return (b["R"][..., m] ** 2).sum() / (b["T"][..., m] ** 2).sum(), b


def test_reaction_share_grows_with_reactivity():
    r0, b0 = _shares(0.0)
    r5, _ = _shares(0.5)
    r1, _ = _shares(1.0)
    assert 0 < r0 < r5 < r1
    # static features have no effect
    m = make_env("arena").groups["static"]
    assert b0["T"][..., m].abs().max() == 0


def test_delay_shifts_ego_perception_onset():
    """Ego-perception part of the reaction = F(a) - F(a) with the react term taken from the null branch. Exactly 0 for
    the first k+1 observations, nonzero afterwards."""
    from rfid.branches import contexts
    for k in (0, 2, 4):
        env = make_env("arena", reactivity=1.0, react_delay=k)
        M, H = 32, 10
        s, _, _ = contexts(env, M, 2, seed=1, burn_in=30)
        noise = env.sample_noise(M, H, 5)
        a = _acts(env, M, H, 6)
        a[4:] = 0
        sn, sf, sg = s.clone(), s.clone(), s.clone()
        diff = []
        for h in range(H):
            nt = env.noise_at(noise, h)
            sn, info_n = env.step(sn, torch.zeros_like(a[h]), nt)
            sf, _ = env.step(sf, a[h], nt)
            sg, _ = env.step(sg, a[h], nt, react_action=info_n["react"])
            diff.append((env.observe(sf).flat() - env.observe(sg).flat()).abs().max())
        diff = torch.stack(diff)
        assert diff[: k + 1].max() == 0, (k, diff)
        assert diff[k + 1] > 0, (k, diff)
