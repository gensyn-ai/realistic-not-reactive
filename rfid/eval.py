"""Metrics (DESIGN.md "Metrics"). Models work in normalised obs space (rfid.data.normalise); actions are raw.

Realism: fact_nmse, ade_8, dist_w1.   Reaction fidelity: total_nmse per group (pooled and per horizon), alpha/beta capture
on "others", react_nmse, rank_spearman, regret; `*_bc` versions subtract the Monte-Carlo noise of the S-sample effect
estimate (stochastic families). All effect quantities are compared in normalised units (raw / obs_std).
Model effects use common random numbers: the plan and the null-plan rollouts of a row get the same generator seed.
"""
from __future__ import annotations

import math

import torch

from .data import normalise, denormalise


def _dev(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _gen(device, seed):
    g = torch.Generator(device=device)
    g.manual_seed(int(seed))
    return g


@torch.no_grad()
def rollout_mean(model, ctx_obs_n, ctx_act, plan, n_samples: int, seed: int, chunk: int = 1024,
                 env=None, stats=None):
    """Chunked rollouts. Inputs on any device (normalised ctx). Returns mean over samples (B,H,D) on CPU and, when
    env/stats given, the per-row mean over samples of env.objective on the denormalised samples (B,)."""
    dev = _dev(model)
    means, objs = [], []
    for ci, i in enumerate(range(0, ctx_obs_n.shape[0], chunk)):
        g = _gen(dev, seed * 1_000_003 + ci)
        r = model.rollout(ctx_obs_n[i:i + chunk].to(dev), ctx_act[i:i + chunk].to(dev), plan[i:i + chunk].to(dev),
                          n_samples, generator=g).float()           # (S,b,H,D)
        means.append(r.mean(0).cpu())
        if env is not None:
            S, b, H, D = r.shape
            raw = denormalise(r, stats).reshape(S * b, H, D)
            pl = plan[i:i + chunk].to(dev).repeat(S, 1, 1)
            objs.append(env.objective(raw, pl).view(S, b).mean(0).float().cpu())
    return torch.cat(means), (torch.cat(objs) if objs else None)


# ------------------------------------------------------------------ realism
def _dyn(groups, D):
    """Mask of non-static features."""
    if groups and "static" in groups:
        return ~groups["static"].cpu()
    return torch.ones(D, dtype=torch.bool)


@torch.no_grad()
def fact_nmse(model, win: dict, n_samples: int, groups: dict | None = None, seed: int = 0, chunk: int = 2048) -> dict:
    """One-step teacher-forced error of the sample-mean prediction relative to persistence (||o_C - o_{C-1}||^2),
    normalised units. win: a window batch (normalised)."""
    pred, _ = rollout_mean(model, win["ctx_obs"], win["ctx_act"], win["act"][:, None], n_samples, seed, chunk)
    keep = _dyn(groups, pred.shape[-1])
    pred = pred[:, 0]
    tgt, cur = win["next_obs"].cpu(), win["ctx_obs"][:, -1].cpu()
    pred, tgt, cur = pred[:, keep], tgt[:, keep], cur[:, keep]
    groups = {g: m[keep] for g, m in (groups or {}).items() if g != "static" and bool(m[keep].any())}
    out = {"fact_nmse": ((pred - tgt) ** 2).sum().item() / max(((tgt - cur) ** 2).sum().item(), 1e-30),
           "fact_mse": ((pred - tgt) ** 2).mean().item()}
    for g, m in groups.items():
        out[f"fact_nmse_{g}"] = ((pred - tgt)[:, m] ** 2).sum().item() / max(((tgt - cur)[:, m] ** 2).sum().item(), 1e-30)
    return out


@torch.no_grad()
def ade(model, win: dict, n_samples: int, seed: int = 0, chunk: int = 2048, groups: dict | None = None) -> dict:
    """Open-loop K-step error of the sample mean under logged actions (win needs fut_obs/fut_act). Per step: RMS over
    non-static features in normalised units; ade_K = mean over windows and steps."""
    pred, _ = rollout_mean(model, win["ctx_obs"], win["ctx_act"], win["fut_act"], n_samples, seed, chunk)
    keep = _dyn(groups, pred.shape[-1])
    err = ((pred - win["fut_obs"].cpu())[..., keep] ** 2).mean(-1).sqrt()     # (B,K)
    K = err.shape[1]
    return {f"ade_{K}": err.mean().item(), f"ade_{K}_curve": err.mean(0).tolist()}


def w1(x: torch.Tensor, y: torch.Tensor, n_q: int = 1000) -> float:
    """1-D Wasserstein-1 between sample sets via quantile functions on a common grid."""
    x, y = x.flatten().double().sort().values, y.flatten().double().sort().values
    q = (torch.arange(n_q, dtype=torch.float64) + 0.5) / n_q
    qx = x[(q * x.numel()).long().clamp(max=x.numel() - 1)]
    qy = y[(q * y.numel()).long().clamp(max=y.numel() - 1)]
    return (qx - qy).abs().mean().item()


def _tile_static(static, S):
    if static is None:
        return None
    return {k: v.repeat(S, *([1] * (v.dim() - 1))) for k, v in static.items()}


def _realism(env, traj, static):
    try:
        return env.realism_stats(traj, static=static) if static is not None else env.realism_stats(traj)
    except TypeError:
        return env.realism_stats(traj)


@torch.no_grad()
def dist_w1(model, rset: dict, env, stats: dict, n_samples: int, seed: int = 0, chunk: int = 1024) -> dict:
    """Closed-loop rollouts under the design-law plan; W1(model, true) / std(true) per realism stat, then the mean."""
    dev = _dev(model)
    ctx = normalise(rset["ctx_obs"], stats)
    trajs = []
    for ci, i in enumerate(range(0, ctx.shape[0], chunk)):
        g = _gen(dev, seed * 1_000_003 + ci)
        r = model.rollout(ctx[i:i + chunk].to(dev), rset["ctx_act"][i:i + chunk].to(dev),
                          rset["plan"][i:i + chunk].to(dev), n_samples, generator=g).float().cpu()
        trajs.append(r)
    r = torch.cat(trajs, 1)                                   # (S,M,H,D)
    S, M, H, D = r.shape
    model_traj = denormalise(r, stats).reshape(S * M, H, D)
    static = rset.get("static")
    ms = _realism(env, model_traj, _tile_static(static, S))
    ts = _realism(env, rset["traj"], static)
    per = {}
    for k, tv in ts.items():
        if k not in ms:
            continue
        mv = ms[k]
        mv = mv[torch.isfinite(mv)]
        if mv.numel() == 0:
            per[k] = float("inf")
            continue
        per[k] = w1(mv.cpu(), tv.cpu()) / max(tv.float().std().item(), 1e-12)
    vals = [v for v in per.values() if math.isfinite(v)]
    return {"dist_w1": sum(vals) / max(len(vals), 1) if len(vals) == len(per) else float("inf"),
            "dist_w1_per_stat": per}


# --------------------------------------------------------- reaction fidelity
@torch.no_grad()
def paired_effects(model, ctx_obs_n, ctx_act, plans, nulls, n_samples: int, seed: int, chunk: int = 1024,
                   env=None, stats=None):
    """Chunked paired rollouts with common random numbers (the plan and the null rollouts of a chunk get generators
    with the same seed, so sample s of both uses the same noise). Returns on CPU:
      e    (B,H,D)  mean over samples of d_s = rollout_plan_s - rollout_null_s
      v    (B,H,D)  sampling variance of that mean, var_s(d_s) / S (unbiased; 0 when S == 1)
      obj  (B,)     mean over samples of env.objective on the denormalised plan samples (when env/stats given)."""
    dev = _dev(model)
    es, vs, objs = [], [], []
    for ci, i in enumerate(range(0, ctx_obs_n.shape[0], chunk)):
        co, ca = ctx_obs_n[i:i + chunk].to(dev), ctx_act[i:i + chunk].to(dev)
        pl = plans[i:i + chunk].to(dev)
        rp = model.rollout(co, ca, pl, n_samples, generator=_gen(dev, seed * 1_000_003 + ci)).float()
        rn = model.rollout(co, ca, nulls[i:i + chunk].to(dev), n_samples,
                           generator=_gen(dev, seed * 1_000_003 + ci)).float()          # (S,b,H,D)
        d = rp - rn
        S = d.shape[0]
        es.append(d.mean(0).cpu())
        vs.append((d.var(0, unbiased=True) / S).cpu() if S > 1 else torch.zeros_like(d[0]).cpu())
        if env is not None:
            _, b, H, D = rp.shape
            raw = denormalise(rp, stats).reshape(S * b, H, D)
            objs.append(env.objective(raw, pl.repeat(S, 1, 1)).view(S, b).mean(0).float().cpu())
    return torch.cat(es), torch.cat(vs), (torch.cat(objs) if objs else None)


@torch.no_grad()
def model_effects(model, bset: dict, stats: dict, env, n_samples: int, seed: int = 0, chunk: int = 1024,
                  return_var: bool = False):
    """e (M,Cn,H,D) in normalised units = mean_S [rollout_s(plan) - rollout_s(null)], CRN per row; and the model's
    predicted objective per candidate (M,Cn) (mean over samples of env.objective on denormalised samples). With
    return_var also v (M,Cn,H,D), the sampling variance of e (see paired_effects)."""
    M, Cn, H, A = bset["plans"].shape
    ctx = normalise(bset["ctx_obs"], stats).repeat_interleave(Cn, 0)
    cact = bset["ctx_act"].repeat_interleave(Cn, 0)
    plans = bset["plans"].reshape(M * Cn, H, A)
    nulls = bset["null_plan"].repeat_interleave(Cn, 0)
    e, v, op = paired_effects(model, ctx, cact, plans, nulls, n_samples, seed, chunk, env, stats)
    D = e.shape[-1]
    out = (e.view(M, Cn, H, D), op.view(M, Cn))
    return out + (v.view(M, Cn, H, D),) if return_var else out


def nmse(e, t, mask=None, dims=None) -> torch.Tensor | float:
    if mask is not None:
        e, t = e[..., mask], t[..., mask]
    if dims is None:
        return ((e - t) ** 2).sum().item() / max((t ** 2).sum().item(), 1e-30)
    return ((e - t) ** 2).sum(dims) / (t ** 2).sum(dims).clamp_min(1e-30)


def effect_keep(T, groups: dict) -> torch.Tensor:
    """Features that enter effect metrics: not in the "static" group and with nonzero true effect somewhere."""
    keep = (T.reshape(-1, T.shape[-1]) ** 2).sum(0) > 0
    if "static" in groups:
        keep = keep & ~groups["static"].to(keep.device)
    return keep


CELL_REL_MIN = 1e-8


def _cell_stats(err2, tgt2, var, m, rel=CELL_REL_MIN):
    """Per-horizon sums over (states, cands, features in m): numerator, denominator, variance; and the valid-h mask
    (true-effect energy >= rel x the group's mean energy over h)."""
    num = err2[..., m].sum((0, 1, 3))
    den = tgt2[..., m].sum((0, 1, 3))
    vs = var[..., m].sum((0, 1, 3)) if var is not None else torch.zeros_like(num)
    ok = (den >= rel * den.mean()) & (den > 0)
    return num, den, vs, ok


def _ratios(num, den, vs, ok):
    """-> per-h nmse (NaN for invalid cells), per-h bias-corrected, pooled, pooled bias-corrected."""
    nan = torch.full_like(num, float("nan"))
    dd = den.clamp_min(1e-30)
    h = torch.where(ok, num / dd, nan)
    hbc = torch.where(ok, (num - vs).clamp_min(0) / dd, nan)
    if not bool(ok.any()):
        return h, hbc, float("nan"), float("nan")
    D = den[ok].sum().item()
    return h, hbc, num[ok].sum().item() / D, max(num[ok].sum().item() - vs[ok].sum().item(), 0.0) / D


def effect_metrics(e, T, D, R, groups: dict, others: str = "others", v=None) -> dict:
    """Pure tensor metrics. e, T, D, R: (M,Cn,H,F) in the same (normalised) units; groups: name -> bool mask (F,).
    v (optional, same shape): sampling variance of e (var_s(d_s)/S); gives the bias-corrected `*_bc` metrics, whose
    squared error has the expected noise contribution sum_features v subtracted (floored at 0) before normalising.
    The "static" group and features with zero true effect are ignored; groups absent from `groups` (or empty after
    masking) are simply not reported. Horizon cells (h, group) whose true-effect energy is below CELL_REL_MIN x the
    group's mean energy over h are reported as NaN and skipped by pooled metrics (and by alpha/beta/react_nmse, using
    the others group's T energy, resp. R energy for react_nmse)."""
    keep = effect_keep(T, groups)
    e, T, D, R = e.double(), T.double(), D.double(), R.double()
    v = v.double() if v is not None else None
    out = {"total_nmse": {}, "total_nmse_h": {}, "total_nmse_bc": {}, "total_nmse_h_bc": {}, "invalid_h": {},
           "n_effect_features": int(keep.sum())}
    masks = {g: m.to(keep.device) & keep for g, m in groups.items() if g != "static"}
    masks = {g: m for g, m in masks.items() if bool(m.any())}
    err2, tgt2 = (e - T) ** 2, T ** 2
    for g, m in list(masks.items()) + [("all", keep)]:
        num, den, vs, ok = _cell_stats(err2, tgt2, v, m)
        h, hbc, p, pbc = _ratios(num, den, vs, ok)
        out["total_nmse"][g], out["total_nmse_bc"][g] = p, pbc
        if g != "all":
            out["total_nmse_h"][g], out["total_nmse_h_bc"][g] = h.tolist(), hbc.tolist()
            if not bool(ok.all()):
                out["invalid_h"][g] = (~ok).nonzero().flatten().tolist()
    if others in masks:
        m = masks[others]
        _, _, _, okT = _cell_stats(err2, tgt2, None, m)
        eo, do, ro = (x[:, :, okT][..., m].flatten() for x in (e, D, R))
        G = torch.tensor([[do @ do, do @ ro], [do @ ro, ro @ ro]], dtype=torch.float64)
        b = torch.tensor([do @ eo, ro @ eo], dtype=torch.float64)
        if eo.numel() and torch.linalg.matrix_rank(G).item() == 2:
            ab = torch.linalg.solve(G, b)
            out["alpha"], out["beta"] = ab[0].item(), ab[1].item()
        else:
            out["alpha"] = (do @ eo).item() / max((do @ do).item(), 1e-30)
            out["beta"] = float("nan")
        rnum, rden, rvs, okR = _cell_stats((e - D - R) ** 2, R ** 2, v, m)
        rh, rhbc, rp, rpbc = _ratios(rnum, rden, rvs, okR)
        out["react_nmse"], out["react_nmse_bc"] = rp, rpbc
        out["react_nmse_h"], out["react_nmse_h_bc"] = rh.tolist(), rhbc.tolist()
        dnum, dden, _, _ = _cell_stats((e - D) ** 2, D ** 2, None, m)
        out["direct_nmse_proxy"] = dnum[okT].sum().item() / max(dden[okT].sum().item(), 1e-30)
    return out


def spearman(x: torch.Tensor, y: torch.Tensor) -> float:
    """Mean rank correlation along the last dim over rows where both sides vary (NaN if none)."""
    ok = ((x.max(-1).values - x.min(-1).values) > 1e-9) & ((y.max(-1).values - y.min(-1).values) > 1e-9)
    if not ok.any():
        return float("nan")
    x, y = x[ok].double(), y[ok].double()
    rx = x.argsort(-1).argsort(-1).double()
    ry = y.argsort(-1).argsort(-1).double()
    rx, ry = rx - rx.mean(-1, keepdim=True), ry - ry.mean(-1, keepdim=True)
    return ((rx * ry).sum(-1) / (rx.norm(dim=-1) * ry.norm(dim=-1) + 1e-12)).mean().item()


def planning_metrics(pred_obj: torch.Tensor, true_obj: torch.Tensor) -> dict:
    """pred_obj, true_obj (M,Cn). regret = (true[oracle best] - true[model choice]) / (max - min of true), averaged
    over states with nonzero spread."""
    spread = true_obj.max(-1).values - true_obj.min(-1).values
    ok = spread > 1e-12
    choice = pred_obj.argmax(-1)
    got = true_obj.gather(-1, choice[:, None]).squeeze(-1)
    reg = (true_obj.max(-1).values - got) / spread.clamp_min(1e-12)
    return {"rank_spearman": spearman(pred_obj, true_obj),
            "regret": reg[ok].mean().item() if ok.any() else float("nan")}


@torch.no_grad()
def evaluate(model, env, stats: dict, test_win: dict, ade_win: dict, rset: dict, bset: dict,
             n_samples: int, seed: int = 0, chunk: int = 1024) -> dict:
    """All metrics. Windows normalised; rset/bset raw (as built by rfid.branches)."""
    groups = {k: v.cpu() for k, v in env.groups.items()}
    model.eval()
    out = {}
    out.update(fact_nmse(model, test_win, n_samples, groups, seed, chunk))
    out.update(ade(model, ade_win, n_samples, seed, chunk, groups))
    out.update(dist_w1(model, rset, env, stats, n_samples, seed, chunk))
    std = stats["obs_std"]
    e, pobj, v = model_effects(model, bset, stats, env, n_samples, seed, chunk, return_var=True)
    out.update(effect_metrics(e, bset["T"] / std, bset["D"] / std, bset["R"] / std, groups, v=v))
    out.update(planning_metrics(pobj, bset["obj"]))
    return out
