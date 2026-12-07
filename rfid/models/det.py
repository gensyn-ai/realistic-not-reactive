"""`det`: deterministic entity-backbone model predicting each entity's (and the global) standardised one-step delta
with MSE, from per-entity heads."""
from __future__ import annotations

import torch.nn.functional as F

from .base import DeltaModel, EntHead


class DetModel(DeltaModel):
    stochastic = False
    default_samples = 1

    def __init__(self, obs_dim, act_dim, ctx, size="m", layout=None, **kw):
        super().__init__(obs_dim, act_dim, ctx, size, layout, **kw)
        self.out = EntHead(self.lay, self.d)

    def loss(self, batch):
        c, y = self.prep(batch)
        loss = F.mse_loss(self.out(*c)[..., 0], y)
        return loss, {"mse": loss.detach()}

    def sample_delta(self, cond, n, generator=None):
        return self.out(*cond)[..., 0]
