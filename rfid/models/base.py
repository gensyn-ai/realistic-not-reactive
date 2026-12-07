"""Common pieces for the learned world-model families (see DESIGN.md, "Model interface").

Time-indexing convention (used by every family, the data pipeline and the evaluator)
------------------------------------------------------------------------------------
All tensors are normalised (train mean/std per feature). C = context length.

    ctx_obs[:, t]  = o_t                    t = 0..C-1   (o_{C-1} is the current observation)
    ctx_act[:, t]  = a_{t-1}                the action that led INTO o_t (zeros when unknown, e.g. t = 0 at episode start)
    act            = a_{C-1}  (B, A)        the current action, taken at o_{C-1}
    next_obs       = o_C      (B, D)        its outcome

Optional K-step training targets:
    fut_obs[:, k]  = o_{C+k}                k = 0..K-1
    fut_act[:, k]  = a_{C-1+k}              the action taken at o_{C-1+k}, i.e. the one that led into o_{C+k}
    When present, next_obs == fut_obs[:, 0] and act == fut_act[:, 0]; `next_obs`/`act` may then be omitted.
    Non-recurrent families train teacher-forced one-step predictions on all K windows; the RSSM filters the whole
    sequence.

Rollout:
    rollout(ctx_obs, ctx_act, plan (B,H,A), n_samples, generator) -> (S,B,H,D) predictions of o_C..o_{C+H-1},
    where plan[:, h] is the action taken at o_{C-1+h} (so plan[:, 0] plays the role of `act`). The model feeds its own
    predictions back (closed loop in model space) and slides the context window: after step h the window is
    o_{h+1..C+h} with actions-into a_{h..C-1+h}. Deterministic families return S = 1 whatever n_samples is.

Delta standardisation: most families predict the standardised one-step change y = (o_C - o_{C-1} - mu) / sigma.
`fit_stats(train_deltas)` (train_deltas: (N, D) one-step differences of the normalised observations of the training
set) sets mu/sigma (and the quantile bins of `ar`). Call it once before training. If it was not called, the first
`loss` call fits the stats from that batch (adequate for det/diff/ebm/jepa; `ar` really wants the full set).

Entity layout
-------------
The flat observation is [ent (N*Fd) | glob (G) | ent_static (N*Fs)] (rfid.core.Obs.flat). `layout` (a dict, see
rfid.core.layout_from_env) = dict(n_ent=N, f_dyn=Fd, n_glob=G, n_static_ent_feats=Fs, glob_static_idx=[...] (indices
inside glob that are static)). layout=None treats the whole vector as global features (N = 0): one global token.
Models only predict the *dynamic* features ("dyn space", Dd = N*Fd + G - |glob_static_idx|, ordered [entity features
entity-major, then dynamic glob features]); static features keep their last context value.

Shared backbone (EntityBackbone): time is folded into the token. Entity token i = MLP([its dynamic features over the C
context steps, its static features, the C context actions, the current action]) + learned index embedding; one global
token = MLP([dynamic glob over C, static glob, actions]). L pre-LN transformer layers across tokens (no temporal
attention). Output: per-entity conditioning (B, N, d) and global conditioning (B, d).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

SIZES = {"s": dict(d=64, layers=2, heads=4), "m": dict(d=128, layers=3, heads=4), "l": dict(d=256, layers=4, heads=8)}


def mlp(i, h, o, n=2, act=nn.GELU):
    layers, d = [], i
    for _ in range(n - 1):
        layers += [nn.Linear(d, h), act()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


def randn(shape, like, generator=None):
    return torch.randn(shape, device=like.device, dtype=like.dtype, generator=generator)


def rand(shape, like, generator=None):
    return torch.rand(shape, device=like.device, dtype=like.dtype, generator=generator)


# ----------------------------------------------------------------------------------------------------- layout
class Layout(nn.Module):
    """Index bookkeeping between the flat observation and (entity, global, static) views. Buffers only."""

    def __init__(self, obs_dim: int, layout: dict | None = None):
        super().__init__()
        lay = dict(layout or {})
        self.N = int(lay.get("n_ent", 0))
        self.Fd = int(lay.get("f_dyn", 0)) if self.N else 0
        self.G = int(lay.get("n_glob", obs_dim if layout is None else 0))
        self.Fs = int(lay.get("n_static_ent_feats", 0)) if self.N else 0
        if self.N * self.Fd + self.G + self.N * self.Fs != obs_dim:
            raise ValueError(f"layout {lay} does not match obs_dim {obs_dim}")
        gs = sorted(int(i) for i in lay.get("glob_static_idx", []) or [])
        gd = [i for i in range(self.G) if i not in set(gs)]
        self.Gd, self.Gs = len(gd), len(gs)
        e = self.N * self.Fd
        self.register_buffer("gd_idx", torch.tensor(gd, dtype=torch.long), persistent=False)
        self.register_buffer("gs_idx", torch.tensor(gs, dtype=torch.long), persistent=False)
        self.register_buffer("dyn_idx", torch.cat([torch.arange(e), e + torch.tensor(gd, dtype=torch.long)]).long(),
                             persistent=False)
        self.Dd = e + self.Gd
        self.D = obs_dim
        self.flat = layout is None

    def split(self, x):
        """x (..., D) -> ent (..., N, Fd), gdyn (..., Gd), est (..., N, Fs), gst (..., Gs)."""
        lead = x.shape[:-1]
        e = self.N * self.Fd
        ent = x[..., :e].reshape(*lead, self.N, self.Fd)
        glob = x[..., e:e + self.G]
        est = x[..., e + self.G:].reshape(*lead, self.N, self.Fs)
        return ent, glob.index_select(-1, self.gd_idx), est, glob.index_select(-1, self.gs_idx)

    def dyn(self, x):
        """(..., D) -> (..., Dd)."""
        return x.index_select(-1, self.dyn_idx)

    def unjoin(self, y):
        """(n, Dd, ...) -> ent (n, N, Fd, ...), glob (n, Gd, ...)."""
        e = self.N * self.Fd
        return y[:, :e].reshape(y.shape[0], self.N, self.Fd, *y.shape[2:]), y[:, e:]

    def scatter(self, y, base=None):
        """dyn-space (n, Dd) -> (n, D): `base` (default zeros) with the dynamic positions replaced by y."""
        out = y.new_zeros(y.shape[0], self.D) if base is None else base.clone()
        return out.index_copy(1, self.dyn_idx, y)


# --------------------------------------------------------------------------------------------- transformer
class Block(nn.Module):
    """Pre-LN transformer block over tokens (no mask). `math_attn` uses explicit softmax attention (twice
    differentiable on every backend; needed by the EBM's double backward)."""

    def __init__(self, d, heads, math_attn=False):
        super().__init__()
        self.h, self.math = heads, math_attn
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ff = mlp(d, 4 * d, d)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, t, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        if self.math:
            a = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(d // self.h), -1) @ v
        else:
            a = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(self.ln2(x))


class Tokens(nn.Module):
    """Token MLP whose input is [per-token features, shared features]; the shared part is projected once per row and
    broadcast (no copy of the shared features per token)."""

    def __init__(self, f_tok, f_shared, d):
        super().__init__()
        self.a = nn.Linear(f_tok, d) if f_tok else None
        self.b = nn.Linear(f_shared, d, bias=self.a is None) if f_shared else None
        self.out = nn.Sequential(nn.GELU(), nn.Linear(d, d))
        self.d = d

    def forward(self, tok, shared):
        """tok (B, T, f_tok) or (B, f_tok) ; shared (B, f_shared)."""
        h = 0
        if self.a is not None:
            h = self.a(tok)
        if self.b is not None:
            s = self.b(shared)
            h = h + (s[:, None] if tok is not None and tok.dim() == 3 else s)
        return self.out(h)


class EntityBackbone(nn.Module):
    """Entity tokens + one global token -> L pre-LN transformer layers -> (per-entity (B,N,d), global (B,d)).

    forward(ent (B,C,N,fe), est (B,N,fs), glob (B,C,fg), gst (B,gs), ctx_act (B,C,A), act (B,A)).
    Time is folded into each token; the context length must equal `ctx` (shorter contexts are left-padded with zeros).
    """

    def __init__(self, n_ent, fe, fs, fg, gs, act_dim, ctx, d, layers, heads, ego_feats=False):
        super().__init__()
        self.N, self.C, self.ego_feats = n_ent, ctx, bool(ego_feats and n_ent)
        fa = ctx * act_dim + act_dim
        self.ent_in = Tokens(ctx * fe + fs, fa + (ctx * fe if self.ego_feats else 0), d) if n_ent else None
        self.idx = nn.Parameter(torch.randn(n_ent, d) * 0.02) if n_ent else None
        self.glob_in = Tokens(ctx * fg + gs, fa, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)

    def _pad(self, x):
        c = x.shape[1]
        if c == self.C:
            return x
        if c > self.C:
            return x[:, -self.C:]
        return torch.cat([x.new_zeros(x.shape[0], self.C - c, *x.shape[2:]), x], 1)

    def forward(self, ent, est, glob, gst, ctx_act, act):
        ent, glob, ctx_act = self._pad(ent), self._pad(glob), self._pad(ctx_act)
        b = act.shape[0]
        acts = torch.cat([ctx_act.reshape(b, -1), act], -1)
        g = self.glob_in(torch.cat([glob.reshape(b, -1), gst], -1), acts)[:, None]
        if self.N:
            et = ent.permute(0, 2, 1, 3).reshape(b, self.N, -1)
            sh = torch.cat([acts, et[:, 0]], -1) if self.ego_feats else acts     # entity 0 = ego (rfid.core.Obs)
            x = torch.cat([self.ent_in(torch.cat([et, est], -1), sh) + self.idx, g], 1)
        else:
            x = g
        for blk in self.blocks:
            x = blk(x)
        x = self.ln(x)
        return x[:, :self.N], x[:, self.N]


class EntHead(nn.Module):
    """Per-entity head (shared over entities) + global head -> (n, Dd, k) in dyn order."""

    def __init__(self, lay: Layout, d, k=1, zero_init=False):
        super().__init__()
        self.lay, self.k = lay, k
        self.e = mlp(d, 2 * d, lay.Fd * k) if lay.N else None
        self.g = mlp(d, 2 * d, lay.Gd * k) if lay.Gd else None
        if zero_init:
            for m in (self.e, self.g):
                if m is not None:
                    nn.init.zeros_(m[-1].weight)
                    nn.init.zeros_(m[-1].bias)

    def forward(self, ce, cg):
        n = cg.shape[0]
        parts = []
        if self.e is not None:
            parts.append(self.e(ce).reshape(n, self.lay.N * self.lay.Fd, self.k))
        if self.g is not None:
            parts.append(self.g(cg).reshape(n, self.lay.Gd, self.k))
        return torch.cat(parts, 1)


class TokenNet(nn.Module):
    """Small transformer over (per-entity value tokens + one global value token), each conditioned on the matching
    backbone output and a shared embedding (noise level / time). Used by `diff` (eps) and `ebm` (denoiser residual).
    forward(y (n,Dd), ce (n,N,d), cg (n,d), emb (n,d)) -> (n, Dd)."""

    def __init__(self, lay: Layout, d, layers, heads, math_attn=False, zero_out=False):
        super().__init__()
        self.lay = lay
        self.e_in = nn.Linear(lay.Fd + d, d) if lay.N else None
        self.idx = nn.Parameter(torch.randn(lay.N, d) * 0.02) if lay.N else None
        self.g_in = nn.Linear(lay.Gd + d, d)
        self.blocks = nn.ModuleList([Block(d, heads, math_attn) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.e_out = nn.Linear(d, lay.Fd) if lay.N else None
        self.g_out = nn.Linear(d, lay.Gd) if lay.Gd else None
        if zero_out:
            for m in (self.e_out, self.g_out):
                if m is not None:
                    nn.init.zeros_(m.weight)
                    nn.init.zeros_(m.bias)

    def forward(self, y, ce, cg, emb):
        lay = self.lay
        ye, yg = lay.unjoin(y)
        g = (self.g_in(torch.cat([yg, cg], -1)) + emb)[:, None]
        if lay.N:
            x = torch.cat([self.e_in(torch.cat([ye, ce], -1)) + emb[:, None] + self.idx, g], 1)
        else:
            x = g
        for blk in self.blocks:
            x = blk(x)
        x = self.ln(x)
        n = y.shape[0]
        parts = []
        if lay.N:
            parts.append(self.e_out(x[:, :lay.N]).reshape(n, -1))
        if lay.Gd:
            parts.append(self.g_out(x[:, lay.N]))
        return torch.cat(parts, -1)


def windows(batch):
    """Flatten a (possibly K-step) batch into teacher-forced one-step windows: (ctx_obs, ctx_act, act, next_obs)
    with leading dim B*K (window k of every row is contiguous per k)."""
    co, ca = batch["ctx_obs"], batch["ctx_act"]
    if "fut_obs" not in batch:
        return co, ca, batch["act"], batch["next_obs"]
    fo, fa = batch["fut_obs"], batch["fut_act"]
    b, c, d = co.shape
    k = fo.shape[1]
    if k == 1:
        return co, ca, fa[:, 0], fo[:, 0]
    obs = torch.cat([co, fo], 1)                    # o_0 .. o_{C+K-1}
    a_in = torch.cat([ca, fa], 1)                   # action leading into each of them
    ow = obs.unfold(1, c + 1, 1)                    # (B, K, D, C+1)
    aw = a_in.unfold(1, c + 1, 1)
    ow = ow.permute(1, 0, 3, 2).reshape(k * b, c + 1, d)
    aw = aw.permute(1, 0, 3, 2).reshape(k * b, c + 1, -1)
    return ow[:, :c], aw[:, :c], aw[:, c], ow[:, c]


def seq(batch):
    """Full sequence (obs (B,T,D), action-into (B,T,A)) with T = C+1 or C+K."""
    if "fut_obs" in batch:
        return torch.cat([batch["ctx_obs"], batch["fut_obs"]], 1), torch.cat([batch["ctx_act"], batch["fut_act"]], 1)
    return (torch.cat([batch["ctx_obs"], batch["next_obs"][:, None]], 1),
            torch.cat([batch["ctx_act"], batch["act"][:, None]], 1))


class WorldModel(nn.Module):
    stochastic = True
    default_samples = 16

    def __init__(self, obs_dim, act_dim, ctx, size="m", layout=None, **kw):
        super().__init__()
        self.obs_dim, self.act_dim, self.ctx, self.size = obs_dim, act_dim, ctx, size
        cfg = dict(SIZES[size])
        self.d, self.layers, self.heads = cfg["d"], cfg["layers"], cfg["heads"]
        self.lay = Layout(obs_dim, layout)
        self.layout = layout
        self.register_buffer("delta_mean", torch.zeros(obs_dim))
        self.register_buffer("delta_std", torch.ones(obs_dim))
        self.register_buffer("fitted", torch.tensor(False))
        self.register_buffer("static_mask", torch.zeros(obs_dim, dtype=torch.bool))

    # ----- static features ---------------------------------------------------------------------------------------
    @torch.no_grad()
    def set_static_mask(self, mask: torch.Tensor):
        """Bool (D,) over flat obs features that are constant (the env's "static" group); held fixed in rollouts."""
        self.static_mask.copy_(torch.as_tensor(mask, dtype=torch.bool, device=self.static_mask.device))

    def hold_static(self, new: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        """Overwrite static features of a predicted obs `new` (n, D) with the last context values `ref` (n, D)."""
        if not bool(self.static_mask.any()):
            return new
        return torch.where(self.static_mask, ref, new)

    # ----- stats -------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def fit_stats(self, train_deltas: torch.Tensor):
        x = train_deltas.reshape(-1, self.obs_dim).to(self.delta_mean)
        self.delta_mean.copy_(x.mean(0))
        self.delta_std.copy_(x.std(0).clamp_min(1e-3) if x.shape[0] > 1 else torch.ones_like(self.delta_std))
        self.fitted.fill_(True)

    def _ensure_fitted(self, ctx_obs, next_obs):
        if not bool(self.fitted):
            self.fit_stats((next_obs - ctx_obs[:, -1]).detach())

    def std_delta(self, prev, nxt):
        return (nxt - prev - self.delta_mean) / self.delta_std

    def unstd_delta(self, prev, y):
        return prev + y * self.delta_std + self.delta_mean

    def step_obs(self, prev, y_dyn):
        """prev (n, D), standardised dyn-space delta (n, Dd) -> next obs (n, D); static features keep prev."""
        dm, ds = self.lay.dyn(self.delta_mean), self.lay.dyn(self.delta_std)
        return self.hold_static(self.lay.scatter(self.lay.dyn(prev) + y_dyn * ds + dm, prev), prev)

    # ----- interface ---------------------------------------------------------------------------------------------
    def loss(self, batch):
        raise NotImplementedError

    def after_step(self):
        pass

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def sample_delta(self, cond, n, generator=None):
        """Standardised dyn-space delta (n, Dd) given conditioning (ce (n,N,d), cg (n,d))."""
        raise NotImplementedError

    def cond(self, ctx_obs, ctx_act, act):
        ent, gd, est, gst = self.lay.split(ctx_obs)
        return self.backbone(ent, est[:, -1], gd, gst[:, -1], ctx_act, act)

    @torch.no_grad()
    def rollout(self, ctx_obs, ctx_act, plan, n_samples=None, generator=None):
        """Generic closed-loop rollout for families that predict the standardised delta from the backbone."""
        s = (n_samples or self.default_samples) if self.stochastic else 1
        b, c, d = ctx_obs.shape
        h = plan.shape[1]
        obs = ctx_obs.unsqueeze(0).expand(s, -1, -1, -1).reshape(s * b, c, d)
        a_in = ctx_act.unsqueeze(0).expand(s, -1, -1, -1).reshape(s * b, c, -1)
        pl = plan.unsqueeze(0).expand(s, -1, -1, -1).reshape(s * b, h, -1)
        out = []
        for t in range(h):
            y = self.sample_delta(self.cond(obs, a_in, pl[:, t]), s * b, generator)
            new = self.step_obs(obs[:, -1], y)
            out.append(new)
            obs = torch.cat([obs[:, 1:], new[:, None]], 1)
            a_in = torch.cat([a_in[:, 1:], pl[:, t, None]], 1)
        return torch.stack(out, 1).reshape(s, b, h, d)


class DeltaModel(WorldModel):
    """WorldModel with the shared entity backbone; predicts the standardised dyn-space delta."""

    def __init__(self, obs_dim, act_dim, ctx, size="m", layout=None, ego_feats=False, **kw):
        super().__init__(obs_dim, act_dim, ctx, size, layout, **kw)
        L = self.lay
        self.backbone = EntityBackbone(L.N, L.Fd, L.Fs, L.Gd, L.Gs, act_dim, ctx, self.d, self.layers, self.heads,
                                       ego_feats=ego_feats)

    def prep(self, batch):
        """-> cond (ce, cg), standardised dyn-space target (n, Dd)."""
        co, ca, act, nxt = windows(batch)
        self._ensure_fitted(co, nxt)
        return self.cond(co, ca, act), self.lay.dyn(self.std_delta(co[:, -1], nxt))


def sinusoidal(t, dim):
    """t (N,) in any range -> (N, dim) features."""
    half = dim // 2
    f = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / half)
    a = t[:, None] * f[None] * 100.0
    return torch.cat([a.sin(), a.cos()], -1)


__all__ = ["WorldModel", "DeltaModel", "EntityBackbone", "EntHead", "TokenNet", "Layout", "Block", "SIZES", "mlp",
           "windows", "seq", "randn", "rand", "sinusoidal", "F"]
