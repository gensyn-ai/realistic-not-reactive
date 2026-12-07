"""`ebm`: conditional energy model over the standardised dyn-space delta, trained by multi-level denoising score
matching and sampled by annealed Langevin dynamics.

Energy (denoiser-residual parameterisation, Salimans & Ho 2021; EDM preconditioning), a sum over tokens:
    E(y; cond, sigma) = sum_i ||y_i - f_i(y; cond, sigma)||^2 / (2 sigma^2),
    f = c_skip(sigma) y + c_out(sigma) Fnet(c_in(sigma) y; cond, emb(log sigma))
where i runs over the entity tokens and the global token, and Fnet is a small transformer (`net_layers`, default 2)
over candidate-delta tokens, each conditioned on its backbone output, with a head shared by all entities (so each
token's energy term is the same scalar function of that token's state). The score is -grad_y E (autograd, so the
model is a genuine scalar energy; training needs a double backward, hence explicit math attention).
Training (DSM, weight sigma^2): y~ = y + sigma eps, sigma log-uniform in [sigma_min, sigma_max];
    loss = || sigma grad_y E(y~) - eps ||^2.
Why DSM rather than NCE: DSM is a regression with a fixed target, needs no negative-sampling design, and is stable at
D ~ 100, whereas NCE with Gaussian/shuffled negatives becomes trivially separable in high dimension.
Sampling: y ~ N(0, sigma_max^2); for each of `n_levels` geometric noise levels, `steps // n_levels` Langevin steps
y <- y - a grad E + sqrt(2a) xi with a = step_scale * sigma_i^2; then one Tweedie denoising step at sigma_min.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .base import DeltaModel, TokenNet, randn, sinusoidal


class EBMModel(DeltaModel):
    def __init__(self, obs_dim, act_dim, ctx, size="m", layout=None, steps=30, n_levels=10, sigma_min=0.02,
                 sigma_max=3.0, step_scale=0.3, net_layers=2, **kw):
        super().__init__(obs_dim, act_dim, ctx, size, layout, **kw)
        self.steps, self.n_levels, self.smin, self.smax, self.step_scale = steps, n_levels, sigma_min, sigma_max, step_scale
        d = self.d
        self.semb = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.net = TokenNet(self.lay, d, net_layers, self.heads, math_attn=True)

    def energy(self, y, cond, sigma):
        """y (N,Dd), cond (ce, cg), sigma (N,1) -> (N,)"""
        s2 = sigma ** 2
        c_skip, c_out, c_in = 1 / (s2 + 1), sigma / (s2 + 1).sqrt(), 1 / (s2 + 1).sqrt()
        emb = self.semb(sinusoidal(sigma.log()[:, 0] / 10, self.d))
        f = c_skip * y + c_out * self.net(c_in * y, cond[0], cond[1], emb)
        return (y - f).pow(2).sum(-1) / (2 * s2[:, 0])

    def grad_e(self, y, cond, sigma, create_graph=False):
        with torch.enable_grad():
            if not y.requires_grad:
                y = y.detach().requires_grad_(True)
            e = self.energy(y, cond, sigma)
            (g,) = torch.autograd.grad(e.sum(), y, create_graph=create_graph)
        return g

    def loss(self, batch):
        c, y = self.prep(batch)
        n = y.shape[0]
        u = torch.rand(n, 1, device=y.device, dtype=y.dtype)
        sigma = torch.exp(math.log(self.smin) + u * (math.log(self.smax) - math.log(self.smin)))
        eps = torch.randn_like(y)
        yn = (y + sigma * eps).requires_grad_(True)
        g = self.grad_e(yn, c, sigma, create_graph=True)
        loss = (sigma * g - eps).pow(2).mean()
        return loss, {"dsm": loss.detach()}

    def sample_delta(self, cond, n, generator=None):
        cond = tuple(c.detach() for c in cond)
        cg = cond[1]
        levels = torch.exp(torch.linspace(math.log(self.smax), math.log(self.smin), self.n_levels))
        per = max(1, self.steps // self.n_levels)
        y = randn((n, self.lay.Dd), cg, generator) * self.smax
        for s in levels.tolist():
            sig = cg.new_full((n, 1), s)
            a = self.step_scale * s ** 2
            for _ in range(per):
                y = y - a * self.grad_e(y, cond, sig) + math.sqrt(2 * a) * randn(y.shape, y, generator)
        sig = cg.new_full((n, 1), self.smin)
        return (y - self.smin ** 2 * self.grad_e(y, cond, sig)).detach()
