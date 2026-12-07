"""`rssm`: Dreamer-style recurrent state-space model (the "memory" family; one recurrent latent per world).

    e_t = Enc(o_t)                                       entity-aware: per-entity tokens [dyn_t, static] + index emb.
                                                         and one global token, `enc_layers` transformer layers, then
                                                         a learned pooling (per-entity projection to k dims,
                                                         flattened, + global token) -> MLP
    h_t = GRU(h_{t-1}, MLP([z_{t-1}, a_{t-1}]))          deterministic state (width 2d), h_{-1} = 0, z_{-1} = 0
    prior  p(z_t | h_t)        = N(mu, sigma)            diagonal, `zdim` (32) dims
    post   q(z_t | h_t, e_t)   = N(mu, sigma)
    decoder (per entity)       y_t = Dec([h_t, z_t], entity static features, entity index)
                               -> standardised one-step DELTA of that entity's dynamic features (global token: the
                               dynamic glob features), o_t = o_{t-1} + delta.
    loss = sum_t [ 0.5 ||y_t - dec||^2 (t >= 1) + kl_w * (alpha KL(sg q || p) + (1-alpha) KL(q || sg p)), free bits ]

The decoder predicts the change from the previous observation (like every other family), not the absolute
observation: an absolute decoder's reconstruction error is large relative to one-step changes, which made the
teacher-forced one-step error (fact_nmse) 5-13x worse than persistence in the pilot.
The sequence is o_0..o_C (or o_0..o_{C+K-1}). Rollout filters the context with the posterior and then imagines with
the prior, sampling z; each step adds the decoded mean delta to the running observation.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import Block, Tokens, WorldModel, mlp, randn, seq


def _gauss(x, min_std=0.1):
    mu, s = x.chunk(2, -1)
    return mu, F.softplus(s) + min_std


def _kl(mu1, s1, mu2, s2):
    return (torch.log(s2 / s1) + (s1 ** 2 + (mu1 - mu2) ** 2) / (2 * s2 ** 2) - 0.5).sum(-1)


class EntityEncoder(nn.Module):
    """o (n, D) -> embedding (n, out). Per-step entity transformer with learned pooling."""

    def __init__(self, lay, d, layers, heads, out, k=None):
        super().__init__()
        self.lay = lay
        self.k = k or max(8, d // 8)
        self.ent = nn.Linear(lay.Fd + lay.Fs, d) if lay.N else None
        self.idx = nn.Parameter(torch.randn(lay.N, d) * 0.02) if lay.N else None
        self.glob = nn.Linear(lay.Gd + lay.Gs, d) if lay.Gd + lay.Gs else None
        self.gbias = nn.Parameter(torch.zeros(d))
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.proj = nn.Linear(d, self.k) if lay.N else None
        self.out = mlp(lay.N * self.k + d, out, out)

    def forward(self, o):
        lay = self.lay
        n = o.shape[0]
        ent, gd, est, gst = lay.split(o)
        g = self.gbias.expand(n, -1)
        if self.glob is not None:
            g = g + self.glob(torch.cat([gd, gst], -1))
        x = g[:, None]
        if lay.N:
            x = torch.cat([self.ent(torch.cat([ent, est], -1)) + self.idx, x], 1)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln(x)
        parts = [self.proj(x[:, :lay.N]).reshape(n, -1)] if lay.N else []
        return self.out(torch.cat(parts + [x[:, lay.N]], -1))


class EntityDecoder(nn.Module):
    """[h, z] (n, s), static features of o -> standardised dyn-space delta (n, Dd); per-entity MLP shared over entities
    with a learned entity-index embedding (one-hot through the first layer)."""

    def __init__(self, lay, s, h):
        super().__init__()
        self.lay = lay
        self.e = Tokens(lay.Fs + lay.N, s, h) if lay.N else None
        self.e_out = nn.Sequential(nn.GELU(), nn.Linear(h, lay.Fd)) if lay.N else None
        self.g = Tokens(lay.Gs, s, h) if lay.Gd else None
        self.g_out = nn.Sequential(nn.GELU(), nn.Linear(h, lay.Gd)) if lay.Gd else None
        self.register_buffer("eye", torch.eye(lay.N), persistent=False)

    def forward(self, hz, est, gst):
        n = hz.shape[0]
        parts = []
        if self.e is not None:
            tok = torch.cat([est, self.eye.expand(n, -1, -1)], -1)
            parts.append(self.e_out(self.e(tok, hz)).reshape(n, -1))
        if self.g is not None:
            parts.append(self.g_out(self.g(gst, hz)))
        return torch.cat(parts, -1)


class RSSMModel(WorldModel):
    def __init__(self, obs_dim, act_dim, ctx, size="m", layout=None, zdim=32, free_bits=1.0, kl_balance=0.8,
                 kl_weight=1.0, enc_layers=None, **kw):
        super().__init__(obs_dim, act_dim, ctx, size, layout, **kw)
        d = self.d * 2  # GRU width: twice the transformer width so parameter counts are comparable
        self.zdim, self.free_bits, self.alpha, self.kl_w = zdim, free_bits, kl_balance, kl_weight
        self.inp = mlp(zdim + act_dim, d, d)
        self.gru = nn.GRUCell(d, d)
        el = max(1, self.layers - 1) if enc_layers is None else enc_layers
        self.embed = EntityEncoder(self.lay, self.d, el, self.heads, d)
        self.prior = mlp(d, d, 2 * zdim)
        self.post = mlp(2 * d, d, 2 * zdim)
        self.dec = EntityDecoder(self.lay, d + zdim, d)
        self.hdim = d

    def _step(self, h, z, a):
        return self.gru(self.inp(torch.cat([z, a], -1)), h)

    def _decode(self, h, z, o_ref):
        _, _, est, gst = self.lay.split(o_ref)
        return self.dec(torch.cat([h, z], -1), est, gst)

    def loss(self, batch):
        obs, a_in = seq(batch)
        b, t, D = obs.shape
        self._ensure_fitted(obs[:, :-1], obs[:, -1])
        e = self.embed(obs.reshape(b * t, D)).view(b, t, -1)
        y = self.lay.dyn(self.std_delta(obs[:, :-1], obs[:, 1:]))          # (b, t-1, Dd): target at steps 1..t-1
        h = obs.new_zeros(b, self.hdim)
        z = obs.new_zeros(b, self.zdim)
        rec, kl = 0.0, 0.0
        for i in range(t):
            h = self._step(h, z, a_in[:, i])
            pm, ps = _gauss(self.prior(h))
            qm, qs = _gauss(self.post(torch.cat([h, e[:, i]], -1)))
            z = qm + qs * torch.randn_like(qm)
            if i > 0:
                rec = rec + 0.5 * (y[:, i - 1] - self._decode(h, z, obs[:, i])).pow(2).sum(-1).mean()
            kl_dyn = _kl(qm.detach(), qs.detach(), pm, ps).mean()
            kl_rep = _kl(qm, qs, pm.detach(), ps.detach()).mean()
            kl = kl + self.alpha * kl_dyn.clamp_min(self.free_bits) + (1 - self.alpha) * kl_rep.clamp_min(self.free_bits)
        rec, kl = rec / max(t - 1, 1), kl / t
        dd = self.lay.Dd
        loss = (rec + self.kl_w * kl) / dd
        return loss, {"rec": rec.detach() / dd, "kl": kl.detach()}

    @torch.no_grad()
    def rollout(self, ctx_obs, ctx_act, plan, n_samples=None, generator=None):
        s = n_samples or self.default_samples
        b, c, d = ctx_obs.shape
        H = plan.shape[1]
        obs = ctx_obs.unsqueeze(0).expand(s, -1, -1, -1).reshape(s * b, c, d)
        a_in = ctx_act.unsqueeze(0).expand(s, -1, -1, -1).reshape(s * b, c, -1)
        pl = plan.unsqueeze(0).expand(s, -1, -1, -1).reshape(s * b, H, -1)
        e = self.embed(obs.reshape(s * b * c, d)).view(s * b, c, -1)
        h = obs.new_zeros(s * b, self.hdim)
        z = obs.new_zeros(s * b, self.zdim)
        for i in range(c):
            h = self._step(h, z, a_in[:, i])
            qm, qs = _gauss(self.post(torch.cat([h, e[:, i]], -1)))
            z = qm + qs * randn(qm.shape, qm, generator)
        o = obs[:, -1]
        out = []
        for i in range(H):
            h = self._step(h, z, pl[:, i])
            pm, ps = _gauss(self.prior(h))
            z = pm + ps * randn(pm.shape, pm, generator)
            o = self.step_obs(o, self._decode(h, z, o))
            out.append(o)
        return torch.stack(out, 1).reshape(s, b, H, d)
