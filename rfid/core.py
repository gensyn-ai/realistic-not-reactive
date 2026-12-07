"""Shared types for the reaction-fidelity study. See DESIGN.md.

Observations are kept structured (Obs) inside environments and flattened to one feature vector per world for models
and metrics. Feature groups ("ego", "others", optionally "global") are boolean masks over the flat vector.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch


@dataclass
class Obs:
    ent: torch.Tensor          # (B, N, Fd) dynamic per-entity features; entity 0 is the ego when entities exist
    ent_static: torch.Tensor   # (B, N, Fs) static per-entity features (types); Fs may be 0
    glob: torch.Tensor         # (B, G) global features; G may be 0

    def flat(self) -> torch.Tensor:
        """(B, D) = [ent.flatten, glob, ent_static.flatten].

        Static features are appended last so models can condition on them (e.g. actor types); they are constant over
        time, sit in the "static" group, and are excluded from every effect metric.
        """
        b = self.ent.shape[0]
        return torch.cat([self.ent.reshape(b, -1), self.glob, self.ent_static.reshape(b, -1)], dim=-1)

    @property
    def batch(self) -> int:
        return self.ent.shape[0]


def groups_for(n_ent: int, f_dyn: int, n_glob: int, ego_ent: bool, extra: dict | None = None,
               n_static: int = 0) -> dict:
    """Standard masks: entity 0 -> "ego" (if ego_ent), other entities -> "others", glob -> "global",
    the trailing `n_static` = N * Fs flattened static features -> "static".

    `extra` maps group name -> list of flat indices to (re)assign, e.g. to put market quantities produced by other
    traders into "others" or the ego's inventory (a glob feature) into "ego". Assignment in `extra` wins.
    """
    d = n_ent * f_dyn + n_glob + n_static
    owner = torch.full((d,), -1, dtype=torch.long)  # 0 ego, 1 others, 2 global, 3 static
    if n_ent:
        ent_owner = torch.ones(n_ent, f_dyn, dtype=torch.long)
        if ego_ent:
            ent_owner[0] = 0
        owner[: n_ent * f_dyn] = ent_owner.reshape(-1)
    owner[n_ent * f_dyn: n_ent * f_dyn + n_glob] = 2
    owner[n_ent * f_dyn + n_glob:] = 3
    names = {0: "ego", 1: "others", 2: "global", 3: "static"}
    out = {n: owner == k for k, n in names.items()}
    for name, idx in (extra or {}).items():
        idx = torch.as_tensor(idx, dtype=torch.long)
        for m in out.values():
            m[idx] = False
        out.setdefault(name, torch.zeros(d, dtype=torch.bool))[idx] = True
    return {k: v for k, v in out.items() if bool(v.any())}


class Env(Protocol):
    act_dim: int
    groups: dict
    device: torch.device

    def reset(self, batch: int, seed: int): ...
    def sample_noise(self, batch: int, steps: int, seed: int) -> dict: ...
    @staticmethod
    def noise_at(noise: dict, t: int) -> dict: ...
    @staticmethod
    def noise_repeat(noise: dict, r: int) -> dict: ...
    def step(self, s, ego_action: torch.Tensor, noise_t: dict, others_action: torch.Tensor | None = None): ...
    def observe(self, s) -> Obs: ...
    def design_action(self, u: torch.Tensor) -> torch.Tensor: ...
    def null_action(self, batch: int) -> torch.Tensor: ...
    def objective(self, traj_flat: torch.Tensor, actions: torch.Tensor) -> torch.Tensor: ...
    def realism_stats(self, traj_flat: torch.Tensor) -> dict: ...


def layout_from_env(env) -> dict:
    """Entity layout of env's flat observation (for rfid.models.build): dict(n_ent, f_dyn, n_glob,
    n_static_ent_feats, glob_static_idx). glob_static_idx = indices inside glob that are in the "static" group
    (e.g. arena node positions). Read from one observed state, so it always matches Obs.flat()."""
    o = env.observe(env.reset(1, 0))
    n, fd = int(o.ent.shape[1]), int(o.ent.shape[2]) if o.ent.dim() == 3 else 0
    g, fs = int(o.glob.shape[-1]), int(o.ent_static.shape[2]) if o.ent_static.dim() == 3 else 0
    if n == 0:
        fd = fs = 0
    off = n * fd
    gs = []
    if "static" in env.groups:
        st = env.groups["static"].cpu()
        gs = [i for i in range(g) if bool(st[off + i])]
    return dict(n_ent=n, f_dyn=fd, n_glob=g, n_static_ent_feats=fs, glob_static_idx=gs)


def make_env(domain: str, device="cpu", **dials):
    if domain == "arena":
        from .envs.arena import make
    elif domain == "market":
        from .envs.market import make
    elif domain == "traffic":
        from .envs.traffic import make
    else:
        raise ValueError(domain)
    return make(device=device, **dials)
