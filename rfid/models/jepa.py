"""`jepa` / `jepa_idm`: per-entity latent predictive model with SIGReg (LeJEPA) instead of an EMA target.

    encoder      z_{t,i} = enc_e(dyn_{t,i})  per entity, shared MLP on that entity's DYNAMIC features at one step only
                 (no static features, no entity-index embedding: a latent that ignores the dynamics cannot satisfy
                 SIGReg); z_{t,g} = enc_g(dynamic glob features at t) when the domain has any.
                 (The pilot's flat encoder saw static features too and collapsed: it satisfied SIGReg across the batch
                 by encoding only static content, so z was constant over time.)
    predictor    the entity backbone over per-entity latents (time folded into tokens; static features and actions
                 enter here only) -> per-entity g_i and global g_g
    target       g_i ~= sg(z_{C,i} - z_{C-1,i}) / sd   (stop-gradient target, `target_sg`, default on: with gradients
                 through the target the encoder took the predictability shortcut in arena, encoding only the slow,
                 nearly deterministic energy channel; latent change / latent spread fell to ~0.005 and position /
                 velocity could not be read out. mactor's working per-actor JEPA also used a stop-grad (EMA) target.)
                 Training: sd = detached per-dim std of the latent change over batch and entities; rollout/readout: sigma_z = running EMA of it). "abs": g ~= z_C.
    loss         pred_mse + sigreg_w * SIGReg(per-entity latents pooled over entities, time and batch; global latents
                 separately, averaged)  [+ idm_w * ||idm(pooled [z_{C-1}, z_C]) - a||^2]
                 + readout decoder MSE (stop-gradient latents).
    readout      per entity: dec_e([z_{C-1,i}, (z_{C,i} - z_{C-1,i}) / sigma_z]) -> that entity's standardised delta;
                 global likewise.
    idm          pooled = [ego pair (entity 0), mean over other entities of the pair, global pair] -> act.
Rollout recurses in latent space (z_new = z + sigma_z * g) and decodes each step. Deterministic: S = 1.

SIGReg: project the batch of embeddings on `n_proj` random unit directions (resampled each call) and integrate the
squared distance between the empirical characteristic function of each 1-D projection and that of N(0,1)
(Epps-Pulley statistic, Gaussian weight, trapezoid rule on t in [0, t_max]); average over directions.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .base import EntityBackbone, WorldModel, mlp, windows


def sigreg(z, n_proj=128, knots=17, t_max=4.0, max_rows=8192):
    """Epps-Pulley sketched isotropic-Gaussian regulariser. z: (N, d). Not scaled by N (LeJEPA's test statistic is),
    so the weight does not change with batch size or context length. Rows are subsampled to `max_rows`."""
    n, d = z.shape
    if n > max_rows:
        z = z[torch.randint(0, n, (max_rows,), device=z.device)]
    u = torch.randn(d, n_proj, device=z.device, dtype=z.dtype)
    u = u / u.norm(dim=0, keepdim=True)
    x = z @ u                                                     # (N, P)
    t = torch.linspace(0, t_max, knots, device=z.device, dtype=z.dtype)
    xt = x.unsqueeze(-1) * t                                      # (N, P, K)
    re, im = xt.cos().mean(0), xt.sin().mean(0)                   # empirical CF
    phi = torch.exp(-0.5 * t ** 2)                                # N(0,1) CF; also the weight
    err = ((re - phi) ** 2 + im ** 2) * phi
    w = torch.full_like(t, t_max / (knots - 1))
    w[0] = w[-1] = w[0] / 2
    stat = 2 * (err * w).sum(-1)                                  # integral over the real line (symmetry)
    return stat.mean()


class JEPAModel(WorldModel):
    stochastic = False
    default_samples = 1

    def __init__(self, obs_dim, act_dim, ctx, size="m", layout=None, target="delta", sigreg_w=100.0, idm_weight=0.0,
                 n_proj=128, dz_momentum=0.99, zdim=None, ego_feats=False, target_sg=True, **kw):
        super().__init__(obs_dim, act_dim, ctx, size, layout, **kw)
        assert target in ("delta", "abs")
        L = self.lay
        # latent width (per entity and global): 32 with entities (a few dynamic features per entity; 32 read out the
        # ego effect much better than 128 in arena), else the token width
        d = self.zd = int(zdim or (32 if L.N else self.d))
        h = self.d                                  # hidden / token width
        self.target_sg = target_sg
        self.target, self.sigreg_w, self.idm_w, self.n_proj, self.mom = target, sigreg_w, idm_weight, n_proj, dz_momentum
        self.has_e, self.has_g = L.N > 0, L.Gd > 0
        self.enc_e = mlp(L.Fd, 2 * h, d, n=3) if self.has_e else None
        self.enc_g = mlp(L.Gd, 2 * h, d, n=3) if self.has_g else None
        self.backbone = EntityBackbone(L.N, d, L.Fs, d if self.has_g else 0, L.Gs, act_dim, ctx, h, self.layers,
                                       self.heads, ego_feats=ego_feats)
        self.pred_e = mlp(h, 2 * h, d) if self.has_e else None
        self.pred_g = mlp(h, 2 * h, d) if self.has_g else None
        self.dec_e = mlp(2 * d, 2 * h, L.Fd, n=3) if self.has_e else None
        self.dec_g = mlp(2 * d, 2 * h, L.Gd, n=3) if self.has_g else None
        n_pool = (4 * d if self.has_e else 0) + (2 * d if self.has_g else 0)
        self.idm = mlp(n_pool, 2 * h, act_dim) if idm_weight > 0 else None
        self.register_buffer("dz_std_e", torch.ones(d))
        self.register_buffer("dz_std_g", torch.ones(d))
        self.register_buffer("dz_init", torch.tensor(False))

    # ------------------------------------------------------------------------------------------- pieces
    def encode(self, o):
        """o (..., D) -> z_e (..., N, d) or None, z_g (..., d) or None. Dynamic features only."""
        ent, gd, _, _ = self.lay.split(o)
        return (self.enc_e(ent) if self.has_e else None), (self.enc_g(gd) if self.has_g else None)

    def _statics(self, o_last):
        _, _, est, gst = self.lay.split(o_last)
        return est, gst

    def _pred(self, ze, zg, est, gst, a_in, act):
        """ze (B,C,N,d), zg (B,C,d) -> standardised latent change (or next latent) per entity / global."""
        b = act.shape[0]
        ze_ = ze if ze is not None else act.new_zeros(b, a_in.shape[1], 0, 0)
        zg_ = zg if zg is not None else act.new_zeros(b, a_in.shape[1], 0)
        ce, cg = self.backbone(ze_, est, zg_, gst, a_in, act)
        return (self.pred_e(ce) if self.has_e else None), (self.pred_g(cg) if self.has_g else None)

    def _decode(self, zpe, zne, zpg, zng):
        """-> standardised dyn-space delta (n, Dd)."""
        parts = []
        if self.has_e:
            n = zpe.shape[0]
            parts.append(self.dec_e(torch.cat([zpe, (zne - zpe) / self.dz_std_e], -1)).reshape(n, -1))
        if self.has_g:
            parts.append(self.dec_g(torch.cat([zpg, (zng - zpg) / self.dz_std_g], -1)))
        return torch.cat(parts, -1)

    def _idm_in(self, zpe, zte, zpg, ztg):
        parts = []
        if self.has_e:
            parts += [zpe[:, 0], zte[:, 0]]
            if zpe.shape[1] > 1:
                parts += [zpe[:, 1:].mean(1), zte[:, 1:].mean(1)]
            else:
                parts += [torch.zeros_like(zpe[:, 0]), torch.zeros_like(zte[:, 0])]
        if self.has_g:
            parts += [zpg, ztg]
        return torch.cat(parts, -1)

    # ---------------------------------------------------------------------------------------------- loss
    def loss(self, batch):
        co, ca, act, nxt = windows(batch)
        self._ensure_fitted(co, nxt)
        c = co.shape[1]
        ze, zg = self.encode(torch.cat([co, nxt[:, None]], 1))          # (B, C+1, N, d), (B, C+1, d)
        est, gst = self._statics(co[:, -1])
        ge, gg = self._pred(None if ze is None else ze[:, :c], None if zg is None else zg[:, :c], est, gst, ca, act)
        with torch.no_grad():
            sde = (ze[:, c] - ze[:, c - 1]).reshape(-1, self.zd).std(0).clamp_min(1e-4) if self.has_e else None
            sdg = (zg[:, c] - zg[:, c - 1]).std(0).clamp_min(1e-4) if self.has_g else None
            if self.training:
                first = not bool(self.dz_init)
                for buf, sd in ((self.dz_std_e, sde), (self.dz_std_g, sdg)):
                    if sd is not None:
                        buf.copy_(sd) if first else buf.mul_(self.mom).add_((1 - self.mom) * sd)
                self.dz_init.fill_(True)
        # standardise by the detached *batch* spread: a lagging running scale would reward shrinking the latent change
        pred_terms, reg_terms, w = [], [], []
        tg = (lambda x: x.detach()) if self.target_sg else (lambda x: x)
        if self.has_e:
            tgt = (tg(ze[:, c]) - tg(ze[:, c - 1])) / sde if self.target == "delta" else tg(ze[:, c])
            pred_terms.append(F.mse_loss(ge, tgt))
            reg_terms.append(sigreg(ze.reshape(-1, self.zd), self.n_proj))
            w.append(float(self.lay.N))
        if self.has_g:
            tgt = (tg(zg[:, c]) - tg(zg[:, c - 1])) / sdg if self.target == "delta" else tg(zg[:, c])
            pred_terms.append(F.mse_loss(gg, tgt))
            reg_terms.append(sigreg(zg.reshape(-1, self.zd), self.n_proj))
            w.append(1.0)
        pred = sum(wi * p for wi, p in zip(w, pred_terms)) / sum(w)
        reg = sum(reg_terms) / len(reg_terms)
        loss = pred + self.sigreg_w * reg
        logs = {"pred": pred.detach(), "sigreg": reg.detach()}
        zpe, zte = (ze[:, c - 1], ze[:, c]) if self.has_e else (None, None)
        zpg, ztg = (zg[:, c - 1], zg[:, c]) if self.has_g else (None, None)
        if self.idm is not None:
            idm = F.mse_loss(self.idm(self._idm_in(zpe, zte, zpg, ztg)), act)
            loss = loss + self.idm_w * idm
            logs["idm"] = idm.detach()
        sg = (lambda x: None if x is None else x.detach())
        rec = F.mse_loss(self._decode(sg(zpe), sg(zte), sg(zpg), sg(ztg)), self.lay.dyn(self.std_delta(co[:, -1], nxt)))
        logs["dec"] = rec.detach()
        if self.has_e:
            logs["dz_rel"] = ((ze[:, c] - ze[:, c - 1]).std() / ze.std().clamp_min(1e-8)).detach()
        return loss + rec, logs

    # ------------------------------------------------------------------------------------------- rollout
    def _advance(self, z, g, sd):
        return z + sd * g if self.target == "delta" else g

    @torch.no_grad()
    def rollout(self, ctx_obs, ctx_act, plan, n_samples=None, generator=None):
        ze, zg = self.encode(ctx_obs)
        est, gst = self._statics(ctx_obs[:, -1])
        a_in = ctx_act
        o = ctx_obs[:, -1]
        out = []
        for t in range(plan.shape[1]):
            ge, gg = self._pred(ze, zg, est, gst, a_in, plan[:, t])
            zne = self._advance(ze[:, -1], ge, self.dz_std_e) if self.has_e else None
            zng = self._advance(zg[:, -1], gg, self.dz_std_g) if self.has_g else None
            y = self._decode(ze[:, -1] if self.has_e else None, zne, zg[:, -1] if self.has_g else None, zng)
            o = self.step_obs(o, y)
            out.append(o)
            if self.has_e:
                ze = torch.cat([ze[:, 1:], zne[:, None]], 1)
            if self.has_g:
                zg = torch.cat([zg[:, 1:], zng[:, None]], 1)
            a_in = torch.cat([a_in[:, 1:], plan[:, t, None]], 1)
        return torch.stack(out, 1)[None]


class JEPAIDMModel(JEPAModel):
    def __init__(self, obs_dim, act_dim, ctx, size="m", layout=None, idm_weight=1.0, **kw):
        super().__init__(obs_dim, act_dim, ctx, size, layout, idm_weight=idm_weight, **kw)
