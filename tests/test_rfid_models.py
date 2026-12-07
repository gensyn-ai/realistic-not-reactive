"""CPU tests for rfid.models: shapes, K-step windows, determinism, training on a linear-Gaussian controlled system and
recovery of the true action effect."""
import pytest
import torch

from rfid.models import FAMILIES, build
from rfid.models.base import windows

D, A = 8, 2


def _system(seed=0):
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(D, D, generator=g))
    return 0.9 * q, torch.randn(D, A, generator=g) * 0.7


def _logs(am, bm, w=256, t=40, noise=0.3, seed=1):
    """x_{t+1} = A x_t + B a_t + noise, a_t ~ U[-1,1]. Returns X (W,T+1,D), U (W,T,A) with U[:,t] taken at X[:,t]."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(w, D, generator=g)
    xs, us = [x], []
    for _ in range(t):
        a = torch.rand(w, A, generator=g) * 2 - 1
        x = x @ am.T + a @ bm.T + noise * torch.randn(w, D, generator=g)
        xs.append(x)
        us.append(a)
    return torch.stack(xs, 1), torch.stack(us, 1)


def _batch(x, u, c, b, g, k=1):
    """Windows in the base.py convention: ctx_act[:, t] is the action that led into ctx_obs[:, t]."""
    w, t1, _ = x.shape
    wi = torch.randint(0, w, (b,), generator=g)
    t0 = torch.randint(0, t1 - c - k + 1, (b,), generator=g)
    idx = t0[:, None] + torch.arange(c + k)
    a_into = torch.cat([torch.zeros(w, 1, A), u], 1)
    obs, ain = x[wi[:, None], idx], a_into[wi[:, None], idx]
    out = dict(ctx_obs=obs[:, :c], ctx_act=ain[:, :c], next_obs=obs[:, c], act=ain[:, c])
    if k > 1:
        out.update(fut_obs=obs[:, c:], fut_act=ain[:, c:])
    return out


@pytest.fixture(scope="module")
def sysdata():
    am, bm = _system()
    x, u = _logs(am, bm)
    return am, bm, x, u


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("c", [1, 4])
def test_shapes(family, c, sysdata):
    _, _, x, u = sysdata
    torch.manual_seed(0)
    m = build(family, D, A, c, "s")
    m.fit_stats((x[:, 1:] - x[:, :-1]).reshape(-1, D))
    g = torch.Generator().manual_seed(0)
    for k in (1, 3):
        loss, logs = m.loss(_batch(x, u, c, 16, g, k))
        assert loss.ndim == 0 and torch.isfinite(loss) and isinstance(logs, dict)
        loss.backward()
    b = _batch(x, u, c, 5, g)
    r = m.rollout(b["ctx_obs"], b["ctx_act"], torch.zeros(5, 3, A), 4, torch.Generator().manual_seed(0))
    s = 4 if m.stochastic else 1
    assert r.shape == (s, 5, 3, D) and torch.isfinite(r).all()


def test_windows_k_step(sysdata):
    _, _, x, u = sysdata
    b = _batch(x, u, 3, 4, torch.Generator().manual_seed(1), k=3)
    co, ca, act, nxt = windows(b)
    assert co.shape == (12, 3, D) and act.shape == (12, A)
    # window 0 is the plain one-step batch
    assert torch.equal(nxt[:4], b["next_obs"]) and torch.equal(act[:4], b["act"]) and torch.equal(co[:4], b["ctx_obs"])
    # window 2: context o_2..o_4, current action a_4 leads into o_5
    assert torch.equal(co[8:, -1], b["fut_obs"][:, 1]) and torch.equal(nxt[8:], b["fut_obs"][:, 2])
    assert torch.equal(act[8:], b["fut_act"][:, 2]) and torch.equal(ca[8:, -1], b["fut_act"][:, 1])


@pytest.mark.parametrize("family", FAMILIES)
def test_rollout_deterministic_given_generator(family, sysdata):
    _, _, x, u = sysdata
    torch.manual_seed(0)
    m = build(family, D, A, 2, "s").eval()
    b = _batch(x, u, 2, 6, torch.Generator().manual_seed(2))
    plan = torch.rand(6, 4, A, generator=torch.Generator().manual_seed(3))
    r1 = m.rollout(b["ctx_obs"], b["ctx_act"], plan, 3, torch.Generator().manual_seed(7))
    r2 = m.rollout(b["ctx_obs"], b["ctx_act"], plan, 3, torch.Generator().manual_seed(7))
    assert torch.equal(r1, r2)


def _train(family, x, u, c=4, steps=250, seed=0):
    torch.manual_seed(seed)
    m = build(family, D, A, c, "s")
    m.fit_stats((x[:, 1:] - x[:, :-1]).reshape(-1, D))
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(steps):
        loss, _ = m.loss(_batch(x, u, c, 128, g))
        opt.zero_grad()
        loss.backward()
        opt.step()
        m.after_step()
        losses.append(loss.item())
    return m.eval(), losses


@pytest.mark.parametrize("family", FAMILIES)
def test_learns_action_effect(family, sysdata):
    am, bm, x, u = sysdata
    m, losses = _train(family, x, u)
    assert sum(losses[-20:]) < sum(losses[:20])
    b = _batch(x, u, 4, 128, torch.Generator().manual_seed(5))
    a = torch.rand(128, A, generator=torch.Generator().manual_seed(6)) * 2 - 1
    plan = torch.zeros(128, 2, A)
    plan[:, 0] = a
    # common random numbers: same generator seed for the plan and the null plan
    r1 = m.rollout(b["ctx_obs"], b["ctx_act"], plan, 16, torch.Generator().manual_seed(3)).mean(0)
    r0 = m.rollout(b["ctx_obs"], b["ctx_act"], torch.zeros_like(plan), 16, torch.Generator().manual_seed(3)).mean(0)
    eff = r1 - r0
    true = torch.stack([a @ bm.T, a @ bm.T @ am.T], 1)       # effect at h=0 and (closed loop) h=1
    corr = torch.corrcoef(torch.stack([eff.flatten(), true.flatten()]))[0, 1].item()
    print(f"{family}: effect corr {corr:.3f}")
    assert corr > 0.5, corr


# ------------------------------------------------------------------ entity layout
LAY = dict(n_ent=3, f_dyn=2, n_glob=4, n_static_ent_feats=2, glob_static_idx=[1, 3])
DL = 3 * 2 + 4 + 3 * 2


def _lay_static_mask():
    m = torch.zeros(DL, dtype=torch.bool)
    m[[7, 9]] = True            # glob static
    m[10:] = True               # entity static
    return m


@pytest.mark.parametrize("family", FAMILIES)
def test_entity_layout_shapes_and_static(family):
    torch.manual_seed(0)
    C, B, H = 4, 5, 3
    m = build(family, DL, A, C, "s", layout=LAY)
    m.fit_stats(torch.randn(512, DL) * (~_lay_static_mask()).float())
    m.set_static_mask(_lay_static_mask())
    x = torch.randn(B, C + 2, DL)
    x[..., _lay_static_mask()] = x[:, :1, _lay_static_mask()]        # static features constant in time
    batch = dict(ctx_obs=x[:, :C], ctx_act=torch.rand(B, C, A), act=torch.rand(B, A), next_obs=x[:, C])
    loss, logs = m.loss(batch)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    m.eval()
    r = m.rollout(x[:, :C], torch.rand(B, C, A), torch.rand(B, H, A), 2, torch.Generator().manual_seed(0))
    assert r.shape == ((2 if m.stochastic else 1), B, H, DL) and torch.isfinite(r).all()
    sm = _lay_static_mask()
    assert torch.equal(r[..., sm], x[:, C - 1, sm][None, :, None].expand_as(r[..., sm]))


def test_layout_split_roundtrip():
    from rfid.models.base import Layout
    lay = Layout(DL, LAY)
    x = torch.arange(DL, dtype=torch.float32)[None]
    ent, gd, est, gst = lay.split(x)
    assert ent.shape == (1, 3, 2) and gd.tolist() == [[6.0, 8.0]] and gst.tolist() == [[7.0, 9.0]]
    assert est.shape == (1, 3, 2) and est[0, 0].tolist() == [10.0, 11.0]
    y = lay.dyn(x)
    assert lay.Dd == 8 and torch.equal(lay.scatter(y, x), x)


def test_layout_from_env_matches_flat():
    from rfid.core import layout_from_env, make_env
    for dom, n in (("arena", 16), ("traffic", 24), ("market", 0)):
        env = make_env(dom)
        lay = layout_from_env(env)
        assert lay["n_ent"] == n
        D = env.observe(env.reset(1, 0)).flat().shape[-1]
        st = env.groups.get("static", torch.zeros(D, dtype=torch.bool))
        from rfid.models.base import Layout
        L = Layout(D, lay)
        dyn = torch.zeros(D, dtype=torch.bool)
        dyn[L.dyn_idx] = True
        assert torch.equal(dyn, ~st), dom      # dyn space == complement of the env's static group


def test_jepa_encoder_ignores_static():
    torch.manual_seed(0)
    m = build("jepa", DL, A, 2, "s", layout=LAY)
    x = torch.randn(4, DL)
    x2 = x.clone()
    x2[:, _lay_static_mask()] += 5.0
    ze, zg = m.encode(x)
    ze2, zg2 = m.encode(x2)
    assert torch.equal(ze, ze2) and torch.equal(zg, zg2)


@pytest.mark.skipif(not __import__("os").environ.get("RFID_SLOW"), reason="slow (~2-4 CPU min); set RFID_SLOW=1")
def test_arena_det_learns_effect_on_others(tmp_path):
    """Entity backbone: on arena with a strong own effect and low noise, det learns the ego's effect on the OTHER
    actors (the flat backbone predicted ~0: others-group effect NMSE ~1.0 at every h)."""
    from rfid.run import main
    out = tmp_path / "r.json"
    main(["--domain", "arena", "--dials", "reactivity=1,ego_strength=3,noise_scale=0.1", "--family", "det",
          "--size", "s", "--ctx", "4", "--steps", "3000", "--lr", "1e-3", "--batch", "256", "--device", "cpu",
          "--worlds", "512", "--log-steps", "200", "--val-worlds", "16", "--test-worlds", "32", "--eval-states", "64",
          "--n-cand", "8", "--horizon", "4", "--realism-states", "16", "--realism-h", "8", "--test-windows", "512",
          "--val-windows", "512", "--cache-dir", str(tmp_path / "cache"), "--out", str(out)])
    import json
    h = json.loads(out.read_text())["metrics"]["total_nmse_h"]["others"]
    assert h[1] < 0.7, h
