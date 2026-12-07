"""Three-branch effect sets (DESIGN.md "Ground truth"). Generic over environments implementing rfid.core.Env.

From a state s and a shared noise sequence:
  N     ego plays null; others decide normally (their decisions o^N_t are recorded)
  F(a)  ego plays plan a (P design-law steps, null afterwards); others decide normally
  Z(a)  ego plays a; others' decisions overridden by o^N_t
T = F - N, D = Z - N, R = T - D, over H steps and all flat obs features (raw units).
Index h = 0..H-1 is the observation after the h-th step from s; plan[:, :, h] is the action taken at that step.
"""
from __future__ import annotations

import torch

from .data import _gen, design_actions


@torch.no_grad()
def contexts(env, M: int, C: int, seed: int, burn_in: int = 30):
    """Reset M worlds and run burn_in design-law steps. Returns (state, ctx_obs (M,C,D), ctx_act (M,C,A)) with the
    batch convention of rfid.data (ctx_act[:, t] = action that led into ctx_obs[:, t]); ctx_obs[:, -1] = observe(state)."""
    if burn_in < C:
        raise ValueError("burn_in must be >= C")
    s = env.reset(M, seed)
    noise = env.sample_noise(M, burn_in, seed + 1)
    acts = design_actions(env, M, burn_in, seed + 2)
    obs, act = [], []
    for t in range(burn_in):
        s, _ = env.step(s, acts[t], env.noise_at(noise, t))
        obs.append(env.observe(s).flat())
        act.append(acts[t])
    ctx_obs = torch.stack(obs[-C:], 1)
    ctx_act = torch.stack(act[-C:], 1)
    return s, ctx_obs, ctx_act


def _flat_traj(env, s, plan, noise, others=None):
    """Roll H steps. plan (B,H,A); others: list of per-step others' actions or None. Returns traj (B,H,D), record."""
    traj, rec = [], []
    for h in range(plan.shape[1]):
        s, info = env.step(s, plan[:, h], env.noise_at(noise, h), None if others is None else others[h])
        traj.append(env.observe(s).flat())
        rec.append(info["others_action"])
    return torch.stack(traj, 1), rec


@torch.no_grad()
def make_branch_set(env, M: int, n_cand: int, P: int, H: int, C: int, seed: int, burn_in: int = 30) -> dict:
    """Returns (CPU tensors, raw units):
      ctx_obs (M,C,D), ctx_act (M,C,A), plans (M,Cn,H,A), null_plan (M,H,A)
      null (M,H,D), fact (M,Cn,H,D), T, D, R (M,Cn,H,D)
      obj (M,Cn) true objective of F(a), obj_null (M,), static (dict of (M,...) or None)
    """
    s, ctx_obs, ctx_act = contexts(env, M, C, seed, burn_in)
    noise = env.sample_noise(M, H, seed + 3)
    A = env.act_dim
    u = torch.rand(M, n_cand, P, A, generator=_gen(seed + 4)).to(env.device)
    null = env.null_action(M * n_cand * H).view(M, n_cand, H, A)
    plans = null.clone()
    plans[:, :, :P] = env.design_action(u)
    null_plan = env.null_action(M * H).view(M, H, A)

    traj_n, rec_n = _flat_traj(env, s.clone(), null_plan, noise)
    sr = s.repeat_interleave(n_cand)
    nr = env.noise_repeat(noise, n_cand)
    pf = plans.reshape(M * n_cand, H, A)
    traj_f, _ = _flat_traj(env, sr.clone(), pf, nr)
    rec_rep = [r.repeat_interleave(n_cand, dim=0) for r in rec_n]
    traj_z, _ = _flat_traj(env, sr.clone(), pf, nr, others=rec_rep)

    D_ = traj_n.shape[-1]
    traj_f = traj_f.view(M, n_cand, H, D_)
    traj_z = traj_z.view(M, n_cand, H, D_)
    T = traj_f - traj_n[:, None]
    Dd = traj_z - traj_n[:, None]
    obj = env.objective(traj_f.reshape(M * n_cand, H, D_), pf).view(M, n_cand)
    obj_null = env.objective(traj_n, null_plan)
    static = env.static_info(s) if hasattr(env, "static_info") else None
    out = dict(ctx_obs=ctx_obs, ctx_act=ctx_act, plans=plans, null_plan=null_plan, null=traj_n, fact=traj_f,
               T=T, D=Dd, R=T - Dd, obj=obj, obj_null=obj_null, static=static)
    return _cpu(out)


@torch.no_grad()
def make_rollout_set(env, M: int, H: int, C: int, seed: int, burn_in: int = 30) -> dict:
    """Closed-loop realism set: contexts, a design-law plan for H steps, and the true trajectory under it."""
    s, ctx_obs, ctx_act = contexts(env, M, C, seed, burn_in)
    noise = env.sample_noise(M, H, seed + 5)
    plan = design_actions(env, M, H, seed + 6).transpose(0, 1).contiguous()  # (M,H,A)
    static = env.static_info(s) if hasattr(env, "static_info") else None
    traj, _ = _flat_traj(env, s, plan, noise)
    return _cpu(dict(ctx_obs=ctx_obs, ctx_act=ctx_act, plan=plan, traj=traj, static=static))


def _cpu(x):
    if isinstance(x, dict):
        return {k: _cpu(v) for k, v in x.items()}
    if torch.is_tensor(x):
        return x.detach().float().cpu() if x.is_floating_point() else x.detach().cpu()
    return x


def effect_shares(T, D, R, groups: dict, scale: torch.Tensor | None = None) -> dict:
    """Per group: ||D||^2/||T||^2, ||R||^2/||T||^2, ||R||^2/(||D||^2+||R||^2) and RMS sizes (features scaled by
    `scale`, e.g. train obs std, when given). The "static" group is skipped. Pooled over states, candidates, horizon and the group's features."""
    if scale is not None:
        sc = scale.to(T.device)
        T, D, R = T / sc, D / sc, R / sc
    out = {}
    for g, m in groups.items():
        if g == "static":
            continue
        m = m.to(T.device)
        t2, d2, r2 = (T[..., m] ** 2).sum().item(), (D[..., m] ** 2).sum().item(), (R[..., m] ** 2).sum().item()
        n = T[..., m].numel()
        out[g] = {
            "share_D": d2 / max(t2, 1e-30), "share_R": r2 / max(t2, 1e-30),
            "frac_R": r2 / max(d2 + r2, 1e-30),
            "rms_T": (t2 / n) ** 0.5, "rms_D": (d2 / n) ** 0.5, "rms_R": (r2 / n) ** 0.5,
        }
    return out
