"""`diff`: conditional DDPM over the standardised dyn-space delta.

Continuous-time cosine schedule (alpha_bar(t) = cos^2((t+s)/(1+s) pi/2)), epsilon prediction. Denoiser: a small
transformer (`den_layers`, default 2) over noisy per-entity delta tokens + one global token, each conditioned on its
backbone output (per-entity / global conditioning) and emb(t), so samples can be jointly coherent across entities.
Sampling: ancestral DDPM (DDIM with eta=1) over `steps` (default 32) uniformly spaced times; x0 estimates are clipped
to +-clip.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .base import DeltaModel, TokenNet, mlp, rand, randn, sinusoidal


def alpha_bar(t, s=0.008):
    return (torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2 / math.cos(s / (1 + s) * math.pi / 2) ** 2).clamp(1e-5, 1.0)


class DiffModel(DeltaModel):
    def __init__(self, obs_dim, act_dim, ctx, size="m", layout=None, steps=32, clip=10.0, den_layers=2, **kw):
        super().__init__(obs_dim, act_dim, ctx, size, layout, **kw)
        self.steps, self.clip = steps, clip
        self.temb = mlp(self.d, self.d, self.d)
        self.den = TokenNet(self.lay, self.d, den_layers, self.heads, zero_out=True)

    def eps(self, x, cond, t):
        return self.den(x, cond[0], cond[1], self.temb(sinusoidal(t, self.d)))

    def loss(self, batch):
        c, y = self.prep(batch)
        t = rand((y.shape[0],), y)
        ab = alpha_bar(t)[:, None]
        eps = torch.randn_like(y)
        xt = ab.sqrt() * y + (1 - ab).sqrt() * eps
        loss = F.mse_loss(self.eps(xt, c, t), eps)
        return loss, {"eps_mse": loss.detach()}

    def sample_delta(self, cond, n, generator=None):
        cg = cond[1]
        x = randn((n, self.lay.Dd), cg, generator)
        ts = torch.linspace(1.0, 0.0, self.steps + 1, device=cg.device, dtype=cg.dtype)
        for i in range(self.steps):
            t, s = ts[i], ts[i + 1]
            ab_t, ab_s = alpha_bar(t), alpha_bar(s)
            eps = self.eps(x, cond, t.expand(n))
            x0 = ((x - (1 - ab_t).sqrt() * eps) / ab_t.sqrt()).clamp(-self.clip, self.clip)
            eps = (x - ab_t.sqrt() * x0) / (1 - ab_t).sqrt()
            if i == self.steps - 1:
                x = x0
                break
            sig = ((1 - ab_s) / (1 - ab_t) * (1 - ab_t / ab_s)).clamp_min(0).sqrt()
            x = ab_s.sqrt() * x0 + (1 - ab_s - sig ** 2).clamp_min(0).sqrt() * eps + sig * randn(x.shape, x, generator)
        return x
