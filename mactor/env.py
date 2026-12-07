"""Arena: a many-player continuous 2-D game with exact counterfactual replay.

Actor 0 is "us" (the ego). The other N-1 actors follow scripted policies that can react to the ego. Everything that
is random enters through an explicit noise dict, so ``step`` is a pure function of (state, ego action, noise). Two
rollouts from one state with the same noise and different ego actions therefore differ only by the effect of the
action: that difference is the ground truth the models are scored against.

Dials (ArenaConfig):
  ego_strength  how hard the ego's pulse pushes others and how fast it harvests (numerator of the own effect)
  noise_scale, wind_scale   exogenous per-actor noise and a hidden common wind (denominator of the own effect)
  reactivity    weight of the ego-dependent terms in the other actors' policies (0 = they ignore us)
  confound      how strongly the *logging* policy of the ego follows the hidden wind (confounding by a hidden cause)
  iota          share of logged steps whose ego action is drawn from the known design law instead
  nuisance_dim  extra observed channels per actor that are irrelevant and mostly unpredictable (AR(1) noise).
                They never affect anything and no action affects them, so their true effect is exactly zero.

Ego action: (ax, ay, pulse) with ax, ay in [-1, 1] and pulse in [0, 1]. The null action is zeros.
Design law for randomised actions: ax, ay ~ U[-1, 1], pulse ~ U[0, 1], independent of everything.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
import math

import torch

GATHERER, CHASER, AVOIDER = 0, 1, 2
N_TYPES = 3
ACT_DIM = 3
DYN_DIM = 5  # per-actor dynamic features that matter: pos(2), vel(2), energy(1). Nuisance channels come after.


@dataclass(frozen=True)
class ArenaConfig:
    n_actors: int = 16            # including the ego (index 0)
    n_nodes: int = 4              # resource nodes
    density: float = 1.0          # actors per unit area; box side = sqrt(n_actors / density)
    dt: float = 0.2
    damp: float = 0.85
    max_speed: float = 1.5
    # own effect
    ego_strength: float = 1.0
    k_pulse: float = 1.5
    r_pulse: float = 1.2
    # exogenous variation
    noise_scale: float = 0.3      # per-actor acceleration noise (std)
    wind_scale: float = 0.5       # hidden common wind (stationary std)
    wind_rho: float = 0.8
    policy_noise: float = 0.2     # noise in the other actors' chosen accelerations
    # other actors
    reactivity: float = 1.0
    r_react: float = 2.0
    lead: float = 0.5             # others anticipate the ego at pos + lead * vel
    social: float = 0.3           # alignment with neighbours' velocity
    r_social: float = 1.0
    type_probs: tuple = (0.4, 0.3, 0.3)   # gatherer, chaser, avoider
    # mechanics
    k_rep: float = 3.0
    r_rep: float = 0.4
    k_wall: float = 4.0
    # resources
    r_harvest: float = 0.6
    harvest_rate: float = 1.5
    regen: float = 0.3
    gather_len: float = 1.0
    energy_decay: float = 0.98
    move_cost: float = 0.02
    # logging policy of the ego
    confound: float = 0.0
    iota: float = 0.0
    log_noise: float = 0.2
    # observation
    observe_types: bool = True
    nuisance_dim: int = 0
    nuisance_rho: float = 0.5

    @property
    def box(self) -> float:
        return math.sqrt(self.n_actors / self.density)

    @property
    def dyn_dim(self) -> int:
        return DYN_DIM + self.nuisance_dim

    @property
    def static_dim(self) -> int:
        return 1 + (N_TYPES if self.observe_types else 0)


@dataclass
class State:
    pos: torch.Tensor         # (B, N, 2)
    vel: torch.Tensor         # (B, N, 2)
    energy: torch.Tensor      # (B, N)
    stock: torch.Tensor       # (B, K)
    wind: torch.Tensor        # (B, 2)   hidden
    nuis: torch.Tensor        # (B, N, nuisance_dim) irrelevant observed channels
    node_pos: torch.Tensor    # (B, K, 2) static
    types: torch.Tensor       # (B, N)   static, long
    gather_gain: torch.Tensor  # (B, N)  static
    react_gain: torch.Tensor  # (B, N)   static (+ approach, - flee, 0 ignore)

    def map(self, fn) -> "State":
        return State(**{f.name: fn(getattr(self, f.name)) for f in fields(self)})

    def clone(self) -> "State":
        return self.map(lambda t: t.clone())

    def __getitem__(self, idx) -> "State":
        return self.map(lambda t: t[idx])

    def repeat_interleave(self, r: int) -> "State":
        return self.map(lambda t: t.repeat_interleave(r, dim=0))

    @property
    def batch(self) -> int:
        return self.pos.shape[0]


@dataclass
class Obs:
    """What a model sees. The wind is not in it."""
    actor_dyn: torch.Tensor     # (B, N, 5 + nuisance_dim)  pos scaled to [-1, 1], vel, energy, then nuisance
    actor_static: torch.Tensor  # (B, N, S)  is_ego (+ type one-hot)
    node_dyn: torch.Tensor      # (B, K, 1)  stock
    node_static: torch.Tensor   # (B, K, 2)  node position scaled to [-1, 1]

    def map(self, fn) -> "Obs":
        return Obs(**{f.name: fn(getattr(self, f.name)) for f in fields(self)})

    def __getitem__(self, idx) -> "Obs":
        return self.map(lambda t: t[idx])

    def with_dyn(self, actor_dyn, node_dyn) -> "Obs":
        return replace(self, actor_dyn=actor_dyn, node_dyn=node_dyn)


def _kernel(d: torch.Tensor, r: float) -> torch.Tensor:
    """Smooth bump with compact support: exactly zero for d >= r."""
    x = (d / r).clamp(max=1.0)
    return (1.0 - x * x) ** 2


def _unit(v: torch.Tensor, eps: float = 1e-6):
    d = v.norm(dim=-1, keepdim=True)
    return v / (d + eps), d.squeeze(-1)


def _clip_norm(v: torch.Tensor, max_norm: float = 1.0) -> torch.Tensor:
    n = v.norm(dim=-1, keepdim=True)
    return v * (max_norm / n.clamp(min=max_norm))


class Arena:
    def __init__(self, cfg: ArenaConfig, device: str | torch.device = "cpu"):
        self.cfg = cfg
        self.device = torch.device(device)

    # ------------------------------------------------------------------ setup
    def _gen(self, seed: int) -> torch.Generator:
        g = torch.Generator(device="cpu")
        g.manual_seed(int(seed))
        return g

    def reset(self, batch: int, seed: int) -> State:
        c, g = self.cfg, self._gen(seed)
        N, K, L = c.n_actors, c.n_nodes, c.box
        pos = torch.rand(batch, N, 2, generator=g) * L
        vel = torch.randn(batch, N, 2, generator=g) * 0.2
        energy = torch.rand(batch, N, generator=g) * 0.5
        stock = 0.5 + 0.5 * torch.rand(batch, K, generator=g)
        wind = torch.randn(batch, 2, generator=g) * c.wind_scale
        node_pos = (0.15 + 0.7 * torch.rand(batch, K, 2, generator=g)) * L
        probs = torch.tensor(c.type_probs).expand(batch * N, N_TYPES)
        types = torch.multinomial(probs, 1, generator=g).view(batch, N)
        types[:, 0] = GATHERER
        gather_gain = torch.where(types == GATHERER, 1.0, 0.4) * (0.8 + 0.4 * torch.rand(batch, N, generator=g))
        sign = torch.zeros(batch, N)
        sign[types == CHASER] = 1.0
        sign[types == AVOIDER] = -1.0
        react_gain = sign * (0.7 + 0.6 * torch.rand(batch, N, generator=g))
        nuis = torch.randn(batch, N, c.nuisance_dim, generator=g)
        s = State(pos, vel, energy, stock, wind, nuis, node_pos, types, gather_gain, react_gain)
        return s.map(lambda t: t.to(self.device))

    def sample_noise(self, batch: int, steps: int, seed: int) -> dict:
        """All randomness for `steps` steps. Leading dims (T, B)."""
        c, g = self.cfg, self._gen(seed)
        N = c.n_actors
        n = dict(
            eps_actor=torch.randn(steps, batch, N, 2, generator=g),
            eps_wind=torch.randn(steps, batch, 2, generator=g),
            eps_policy=torch.randn(steps, batch, N, 2, generator=g),
            eps_log=torch.randn(steps, batch, ACT_DIM, generator=g),
            u_rand=torch.rand(steps, batch, generator=g),
            a_rand=torch.rand(steps, batch, ACT_DIM, generator=g),
        )
        n["eps_nuis"] = torch.randn(steps, batch, N, c.nuisance_dim, generator=g)   # drawn last: other draws unchanged
        return {k: v.to(self.device) for k, v in n.items()}

    @staticmethod
    def noise_at(noise: dict, t: int) -> dict:
        return {k: v[t] for k, v in noise.items()}

    @staticmethod
    def noise_repeat(noise: dict, r: int) -> dict:
        """Repeat along the batch dim (dim 1 of (T, B, ...)), matching State.repeat_interleave."""
        return {k: v.repeat_interleave(r, dim=1) for k, v in noise.items()}

    # --------------------------------------------------------------- policies
    def _gather_dir(self, s: State) -> torch.Tensor:
        """(B, N, 2) direction toward well-stocked nearby nodes."""
        c = self.cfg
        rel = s.node_pos[:, None, :, :] - s.pos[:, :, None, :]            # (B, N, K, 2)
        u, d = _unit(rel)
        w = torch.softmax(torch.log(s.stock.clamp(min=1e-6))[:, None, :] - d / c.gather_len, dim=-1)
        return (w[..., None] * u).sum(2)

    def others_policy(self, s: State, eps_policy: torch.Tensor) -> torch.Tensor:
        """Accelerations chosen by actors 1..N-1, shape (B, N-1, 2). Depends on the ego only through `reactivity`."""
        c = self.cfg
        gather = s.gather_gain[..., None] * self._gather_dir(s)
        # reaction to the ego: approach or flee its anticipated position
        target = s.pos[:, :1] + c.lead * s.vel[:, :1]
        u0, d0 = _unit(target - s.pos)
        react = c.reactivity * (s.react_gain * _kernel(d0, c.r_react))[..., None] * u0
        # alignment with neighbours' velocity; the ego counts as a neighbour with weight `reactivity`
        dist = torch.cdist(s.pos, s.pos)
        w = _kernel(dist, c.r_social)
        w = w * (1.0 - torch.eye(c.n_actors, device=w.device))
        col = torch.ones(c.n_actors, device=w.device)
        col[0] = c.reactivity
        w = w * col
        nbr = (w[..., None] * s.vel[:, None, :, :]).sum(2) / (w.sum(-1, keepdim=True) + 1e-6)
        has = (w.sum(-1, keepdim=True) > 1e-6).float()
        align = c.social * has * (nbr - s.vel)
        b = gather + react + align + c.policy_noise * eps_policy
        return _clip_norm(b)[:, 1:]

    def peek_wind(self, s: State, eps_wind: torch.Tensor) -> torch.Tensor:
        """The wind that will act during this step. Hidden from models; the logging policy sees it."""
        c = self.cfg
        return c.wind_rho * s.wind + math.sqrt(1 - c.wind_rho ** 2) * c.wind_scale * eps_wind

    def design_action(self, a_rand: torch.Tensor) -> torch.Tensor:
        """Map U[0,1]^3 draws to the design law."""
        return torch.cat([a_rand[..., :2] * 2 - 1, a_rand[..., 2:]], dim=-1)

    def logged_action(self, s: State, noise_t: dict):
        """Ego action as it appears in logs, and the flag saying whether it was randomised.

        Non-randomised steps follow the hidden wind with weight `confound`, so the logged acceleration predicts the
        drift of every actor without causing it.
        """
        c = self.cfg
        heur = self._gather_dir(s)[:, 0]
        wind = self.peek_wind(s, noise_t["eps_wind"]) / max(c.wind_scale, 1e-6)
        axy = (1 - c.confound) * heur + c.confound * 0.7 * wind + c.log_noise * noise_t["eps_log"][:, :2]
        d0 = (s.pos - s.pos[:, :1]).norm(dim=-1)[:, 1:]
        crowd = _kernel(d0, c.r_pulse).sum(-1)
        pulse = 0.5 * crowd + c.log_noise * noise_t["eps_log"][:, 2]
        a_pol = torch.cat([axy.clamp(-1, 1), pulse.clamp(0, 1)[:, None]], dim=-1)
        randomised = noise_t["u_rand"] < c.iota
        a = torch.where(randomised[:, None], self.design_action(noise_t["a_rand"]), a_pol)
        return a, randomised

    # ------------------------------------------------------------------- step
    def step(self, s: State, ego_action: torch.Tensor, noise_t: dict, others_action: torch.Tensor | None = None):
        """One step. Pure function of its arguments. Returns (next state, info).

        `others_action` overrides the scripted policies (used to hold the others fixed across branches).
        """
        c = self.cfg
        a = torch.cat([ego_action[:, :2].clamp(-1, 1), ego_action[:, 2:].clamp(0, 1)], dim=-1)
        b = self.others_policy(s, noise_t["eps_policy"]) if others_action is None else others_action
        chosen = torch.cat([a[:, None, :2], b], dim=1)                      # (B, N, 2)

        rel = s.pos[:, :, None, :] - s.pos[:, None, :, :]                   # (B, N, N, 2): i minus j
        u, d = _unit(rel)
        eye = torch.eye(c.n_actors, device=d.device)
        rep = c.k_rep * ((1 - (d / c.r_rep).clamp(max=1.0)) * (1 - eye))[..., None] * u
        rep = rep.sum(2)
        # the ego's pulse pushes nearby actors away from it
        u0, d0 = u[:, :, 0], d[:, :, 0]                                     # from the ego to each actor
        push = c.ego_strength * c.k_pulse * a[:, 2, None, None] * _kernel(d0, c.r_pulse)[..., None] * u0
        push[:, 0] = 0.0
        L = c.box
        wall = c.k_wall * ((-s.pos).clamp(min=0) - (s.pos - L).clamp(min=0))
        wind = self.peek_wind(s, noise_t["eps_wind"])
        acc = chosen + rep + push + wall + wind[:, None, :] + c.noise_scale * noise_t["eps_actor"]
        vel = _clip_norm(c.damp * s.vel + c.dt * acc, c.max_speed)
        pos = s.pos + c.dt * vel

        # harvesting: actors near a node share what is taken from it
        dn = (s.pos[:, :, None, :] - s.node_pos[:, None, :, :]).norm(dim=-1)  # (B, N, K)
        rate = c.harvest_rate * c.dt * _kernel(dn, c.r_harvest)
        mult = torch.ones(c.n_actors, device=rate.device)
        mult[0] = c.ego_strength
        rate = rate * mult[None, :, None]
        tot = rate.sum(1)                                                   # (B, K)
        taken = s.stock * (1 - torch.exp(-tot))
        gain = (rate * (taken / (tot + 1e-8))[:, None, :]).sum(-1)          # (B, N)
        energy = c.energy_decay * s.energy + gain - c.move_cost * chosen.pow(2).sum(-1)
        stock = s.stock - taken + c.regen * c.dt * (1 - s.stock)

        nuis = c.nuisance_rho * s.nuis + math.sqrt(1 - c.nuisance_rho ** 2) * noise_t["eps_nuis"]
        nxt = replace(s, pos=pos, vel=vel, energy=energy, stock=stock, wind=wind, nuis=nuis)
        return nxt, {"others_action": b, "ego_action": a}

    # ------------------------------------------------------------ observation
    def observe(self, s: State) -> Obs:
        c = self.cfg
        L = c.box
        actor_dyn = torch.cat([s.pos / L * 2 - 1, s.vel, s.energy[..., None], s.nuis], dim=-1)
        is_ego = torch.zeros(s.batch, c.n_actors, 1, device=s.pos.device)
        is_ego[:, 0] = 1.0
        static = [is_ego]
        if c.observe_types:
            static.append(torch.nn.functional.one_hot(s.types, N_TYPES).float())
        return Obs(actor_dyn, torch.cat(static, -1), s.stock[..., None], s.node_pos / L * 2 - 1)

    # --------------------------------------------------------------- rollouts
    def rollout(self, s: State, first_action: torch.Tensor, noise: dict, horizon: int):
        """Apply `first_action` at step 0 and the null action afterwards; others follow their policies.

        Returns stacked observations after each step: actor_dyn (H, B, N, D), node_dyn (H, B, K, 1).
        """
        null = torch.zeros_like(first_action)
        ad, nd = [], []
        for h in range(horizon):
            s, _ = self.step(s, first_action if h == 0 else null, self.noise_at(noise, h))
            o = self.observe(s)
            ad.append(o.actor_dyn)
            nd.append(o.node_dyn)
        return torch.stack(ad), torch.stack(nd)
