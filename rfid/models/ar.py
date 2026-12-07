"""`ar`: per-feature quantile-binned delta tokens (independent categoricals given the backbone), cross-entropy, from
per-entity heads (each entity's bins come from its own conditioning vector).

Each dynamic feature's standardised delta is discretised into `n_bins` bins whose edges are quantiles of the training
deltas at levels linspace(tail_q, 1 - tail_q) (`fit_stats`); values outside the outer edges are assigned to the outer
bins. Sampling draws a bin per feature, then a value uniformly within the bin, so samples never leave
[q_tail, q_{1-tail}] of the training deltas (the earlier min/max outer edges let rare extreme draws compound in closed
loop). Point masses (many identical deltas, e.g. a feature that is often unchanged) produce repeated edges; such
values are assigned to the zero-width bin so they are reproduced exactly.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .base import DeltaModel, EntHead, rand


class ARModel(DeltaModel):
    def __init__(self, obs_dim, act_dim, ctx, size="m", layout=None, n_bins=64, tail_q=1e-3, **kw):
        super().__init__(obs_dim, act_dim, ctx, size, layout, **kw)
        self.nb, self.tail_q = n_bins, tail_q
        self.out = EntHead(self.lay, self.d, n_bins)
        self.register_buffer("edges", torch.linspace(-3, 3, n_bins + 1).repeat(self.lay.Dd, 1))  # (Dd, nb+1)

    @torch.no_grad()
    def fit_stats(self, train_deltas):
        super().fit_stats(train_deltas)
        x = train_deltas.reshape(-1, self.obs_dim).to(self.edges)
        if x.shape[0] > 200_000:
            x = x[torch.randperm(x.shape[0], device=x.device)[:200_000]]
        y = self.lay.dyn((x - self.delta_mean) / self.delta_std)
        q = torch.linspace(self.tail_q, 1 - self.tail_q, self.nb + 1, device=y.device, dtype=y.dtype)
        e = torch.quantile(y, q, dim=0).T.contiguous()          # (Dd, nb+1)
        self.edges.copy_(torch.cummax(e, 1).values)

    def tokens(self, y):
        """(N, Dd) standardised deltas -> (N, Dd) bin indices."""
        inner = self.edges[:, 1:-1].contiguous()
        yt = y.T.contiguous()
        lo = torch.searchsorted(inner, yt, right=False)
        hi = torch.searchsorted(inner, yt, right=True)
        idx = torch.where(hi - lo >= 2, lo + 1, lo)
        return idx.clamp_(0, self.nb - 1).T

    def loss(self, batch):
        c, y = self.prep(batch)
        logits = self.out(*c)
        loss = F.cross_entropy(logits.reshape(-1, self.nb), self.tokens(y).reshape(-1))
        return loss, {"ce": loss.detach()}

    def sample_delta(self, cond, n, generator=None):
        logits = self.out(*cond)                                   # (n, Dd, nb)
        u = rand(logits.shape, logits, generator).clamp_(1e-10, 1 - 1e-7)
        idx = (logits - torch.log(-torch.log(u))).argmax(-1)       # Gumbel-max categorical sample, (n, Dd)
        e = self.edges.unsqueeze(0).expand(idx.shape[0], -1, -1)
        lo = e.gather(2, idx[..., None])[..., 0]
        hi = e.gather(2, idx[..., None] + 1)[..., 0]
        return lo + (hi - lo) * rand(lo.shape, lo, generator)
