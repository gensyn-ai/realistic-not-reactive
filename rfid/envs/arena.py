"""Arena adapter for the reaction-fidelity study (wraps mactor.env.Arena, adds `react_delay`).

Others' decision
----------------
The other actors' chosen acceleration is b = clip(base + react) (B, N-1, 2), where
  base  = gathering + alignment with the *other* actors + policy noise
  react = reactivity * [approach/flee the ego's anticipated position + alignment contribution of the ego]
`info["others_action"]` is the FULL decision b, and the frozen branch overrides b. So D = pure mechanics (push,
repulsion, harvesting with others' decisions frozen at their null values) and R = everything mediated by others'
decisions, including their ego-blind habits responding to a displaced state; R is generally nonzero at reactivity 0.
`react_delay` = k: `react` at step t is computed from the whole configuration (positions and velocities of all actors) as
it was k steps earlier, kept in a shift buffer in the state. `step(..., react_action=...)` overrides only the react term
(diagnostics: the ego-perception part of the reaction is F - F[react from null], exactly 0 for the first k+1 steps).

Observation: ent = actor_dyn (B, 16, 5) [pos scaled to [-1,1], vel, energy]; glob = [node stock (K), node positions
(K*2, scaled to [-1,1], static)]; ent_static = is_ego + type one-hot (B, 16, 4). Flat layout (core.Obs.flat):
[ent 80 | stock 4 | node_pos 8 | ent_static 64] = 156. Groups: ego, others, global (stock), static (node_pos + ent_static).
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
import torch

from mactor.env import Arena, ArenaConfig, State, _clip_norm, _kernel, _unit
from ..core import Obs, groups_for

F_DYN = 5


@dataclass
class RState(State):
    hist_pos: torch.Tensor    # (B, k+1, N, 2) positions, oldest first; [:, -1] == pos
    hist_vel: torch.Tensor    # (B, k+1, N, 2)

    def map(self, fn) -> "RState":
        return RState(**{f.name: fn(getattr(self, f.name)) for f in fields(self)})


class RArena(Arena):
    def __init__(self, cfg: ArenaConfig, react_delay: int = 0, device="cpu"):
        if cfg.nuisance_dim:
            raise ValueError("rfid arena uses nuisance_dim = 0")
        super().__init__(cfg, device)
        self.react_delay = int(react_delay)
        if self.react_delay < 0:
            raise ValueError("react_delay must be >= 0")
        self.n_ent = cfg.n_actors
        K = cfg.n_nodes
        self.n_glob = 3 * K                                   # stock (K) + node positions (2K)
        self.f_static = cfg.static_dim
        self.node_idx = list(range(self.n_ent * F_DYN + K, self.n_ent * F_DYN + 3 * K))
        self.obs_dim = self.n_ent * F_DYN + self.n_glob + self.n_ent * self.f_static
        self.act_dim = 3
        self.groups = groups_for(self.n_ent, F_DYN, self.n_glob, ego_ent=True, extra={"static": self.node_idx},
                                 n_static=self.n_ent * self.f_static)
        self.ego_energy_idx = 4  # entity 0, feature 4

    # ------------------------------------------------------------------ state
    def reset(self, batch: int, seed: int) -> RState:
        s = super().reset(batch, seed)
        k1 = self.react_delay + 1
        hp = s.pos[:, None].expand(-1, k1, -1, -1).clone()
        hv = s.vel[:, None].expand(-1, k1, -1, -1).clone()
        return RState(**{f.name: getattr(s, f.name) for f in fields(State)}, hist_pos=hp, hist_vel=hv)

    # --------------------------------------------------------------- policies
    def _align(self, pos, vel, ego_w: float):
        c = self.cfg
        dist = torch.cdist(pos, pos)
        w = _kernel(dist, c.r_social)
        w = w * (1.0 - torch.eye(c.n_actors, device=w.device))
        col = torch.ones(c.n_actors, device=w.device)
        col[0] = ego_w
        w = w * col
        nbr = (w[..., None] * vel[:, None, :, :]).sum(2) / (w.sum(-1, keepdim=True) + 1e-6)
        has = (w.sum(-1, keepdim=True) > 1e-6).float()
        return c.social * has * (nbr - vel)

    def base_policy(self, s: RState, eps_policy: torch.Tensor) -> torch.Tensor:
        """Ego-blind part of the others' decision, (B, N, 2) (row 0 unused)."""
        c = self.cfg
        gather = s.gather_gain[..., None] * self._gather_dir(s)
        return gather + self._align(s.pos, s.vel, 0.0) + c.policy_noise * eps_policy

    def react_policy(self, s: RState) -> torch.Tensor:
        """Ego-perceiving part of the others' decision, (B, N-1, 2), from the configuration k steps ago."""
        c = self.cfg
        pos, vel = s.hist_pos[:, 0], s.hist_vel[:, 0]
        target = pos[:, :1] + c.lead * vel[:, :1]
        u0, d0 = _unit(target - pos)
        react = c.reactivity * (s.react_gain * _kernel(d0, c.r_react))[..., None] * u0
        if c.reactivity != 0.0:
            react = react + (self._align(pos, vel, c.reactivity) - self._align(pos, vel, 0.0))
        return react[:, 1:]

    def others_policy(self, s: RState, eps_policy: torch.Tensor, react: torch.Tensor | None = None) -> torch.Tensor:
        if react is None:
            react = self.react_policy(s)
        b = self.base_policy(s, eps_policy)
        b = torch.cat([b[:, :1], b[:, 1:] + react], dim=1)
        return _clip_norm(b)[:, 1:]

    # ------------------------------------------------------------------- step
    def step(self, s: RState, ego_action, noise_t: dict, others_action=None, react_action=None):
        react = self.react_policy(s) if react_action is None else react_action
        b = self.others_policy(s, noise_t["eps_policy"], react) if others_action is None else others_action
        nxt, info = Arena.step(self, s, ego_action, noise_t, others_action=b)
        hp = torch.cat([s.hist_pos[:, 1:], nxt.pos[:, None]], dim=1)
        hv = torch.cat([s.hist_vel[:, 1:], nxt.vel[:, None]], dim=1)
        nxt = replace(nxt, hist_pos=hp, hist_vel=hv)
        return nxt, {"others_action": b, "react": react, "ego_action": info["ego_action"]}

    # ------------------------------------------------------------ observation
    def observe(self, s: RState) -> Obs:
        o = Arena.observe(self, s)
        b = s.stock.shape[0]
        node = (s.node_pos / self.cfg.box * 2 - 1).reshape(b, -1)
        return Obs(ent=o.actor_dyn, ent_static=o.actor_static, glob=torch.cat([s.stock, node], -1))

    def static_info(self, s: RState) -> dict:
        """Per-world static quantities needed by realism_stats (node positions in observation coordinates)."""
        return {"node_pos": s.node_pos / self.cfg.box * 2 - 1}

    # ------------------------------------------------------------ protocol
    def design_action(self, u: torch.Tensor) -> torch.Tensor:
        return torch.cat([u[..., :2] * 2 - 1, u[..., 2:]], dim=-1)

    def null_action(self, batch: int) -> torch.Tensor:
        return torch.zeros(batch, self.act_dim, device=self.device)

    def unflat(self, traj: torch.Tensor):
        """(..., D) -> ent (..., N, 5), glob (..., 3K) = [stock, node_pos]."""
        n = self.n_ent * F_DYN
        return traj[..., :n].reshape(*traj.shape[:-1], self.n_ent, F_DYN), traj[..., n:n + self.n_glob]

    def objective(self, traj_flat: torch.Tensor, actions: torch.Tensor | None = None) -> torch.Tensor:
        """Ego energy at the end of the horizon. traj_flat (B, H, D) holds the H observations *after* the branching
        state, so across candidates from one state this equals the ego's energy gain over the horizon up to a constant
        shared by all candidates (the starting energy)."""
        return traj_flat[:, -1, self.ego_energy_idx]

    def realism_stats(self, traj_flat: torch.Tensor, static: dict | None = None) -> dict:
        """traj_flat (B, H, D). Returns 1-D sample sets: speed, nearest-neighbour distance (box units), energy change,
        distance to nearest node (true node positions from `static` if given, else read from the trajectory)."""
        ent, glob = self.unflat(traj_flat)
        half = self.cfg.box / 2
        pos = ent[..., :2] * half                     # box units (offset irrelevant for distances)
        out = {"speed": ent[..., 2:4].norm(dim=-1).reshape(-1)}
        b, h, n, _ = pos.shape
        p = pos.reshape(b * h, n, 2)
        d = torch.cdist(p, p) + torch.eye(n, device=p.device) * 1e9
        out["nn_dist"] = d.min(-1).values.reshape(-1)
        out["energy_change"] = (ent[:, 1:, :, 4] - ent[:, :-1, :, 4]).reshape(-1)
        if static is not None and "node_pos" in static:
            node = static["node_pos"].to(pos.device)[:, None] * half          # (B, 1, K, 2)
        else:
            node = glob[..., self.cfg.n_nodes:].reshape(b, h, -1, 2) * half   # (B, H, K, 2)
        dn = (pos[:, :, :, None, :] - node[:, :, None]).norm(dim=-1).min(-1).values
        out["node_dist"] = dn.reshape(-1)
        return out


def make(device="cpu", reactivity: float = 1.0, react_delay: int = 0, ego_strength: float = 1.0, **kw) -> RArena:
    allowed = {f.name for f in fields(ArenaConfig)}
    bad = set(kw) - allowed
    if bad:
        raise ValueError(f"unknown arena dials: {sorted(bad)}")
    cfg = ArenaConfig(reactivity=float(reactivity), ego_strength=float(ego_strength), confound=0.0, iota=1.0,
                      nuisance_dim=0, **kw)
    return RArena(cfg, react_delay=int(react_delay), device=device)
