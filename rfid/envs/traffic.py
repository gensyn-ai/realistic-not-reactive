"""Traffic: a vectorised 3-lane ring road with IDM car-following and MOBIL lane changes (reaction-fidelity domain).

Vehicle 0 is the ego. Vehicles 1..N-1 ("others") drive with IDM (longitudinal) and MOBIL (lane changes) with
per-vehicle parameters drawn at reset. All randomness enters through the explicit noise dict, so `step` is a pure
function of (state, ego action, noise_t, others_action).

Others' decision (info["others_action"], (B, N-1, 2)):
  [..., 0]  chosen acceleration in m/s^2 (IDM, blended over reactivity, plus acceleration noise, clipped to
            [-b_max, a_max_i]);
  [..., 1]  lane-change choice in {-1, 0, +1} (MOBIL incentive + noise, safety, cooldown, step-parity rule).
Everything downstream of these numbers is mechanics and is identical in all branches: lane bounds, speed limits
[0, v_max], trapezoidal integration, ring wrap, cooldown bookkeeping, and the hard no-overlap clamp.

Ego as a physical body ("ego yields" rule)
------------------------------------------
The hard no-overlap clamp acts between non-ego vehicles (a follower that would overlap its leader is put at bumper
contact behind it and takes the leader's speed; counted in info["collision_others"]) and on the ego as a follower (the
ego is clamped behind its leader; counted in info["collision_ego"]). A non-ego vehicle that runs into the ego from
behind or cuts into it is NOT displaced: the overlap is allowed (the ego is "ghosted"), counted in
info["collision_ego"] and penalised in the objective. Reason: the others' state must never depend on the ego except
through the others' decisions, otherwise at reactivity = 0 the ego-blind decisions of a displaced vehicle would differ
between branches and the reaction effect could not be exactly 0 (DESIGN.md test contract). Consequently the direct
effect of the ego on the others' *state* is exactly zero, and the direct effect on the others' *observation* is purely
physical-occupancy: each vehicle's observed gap to the vehicle ahead in its lane counts the ego (our car occupies space).

Reactivity (dial r): every quantity of the others' decision rule that involves surrounding vehicles is computed twice,
once in a world where the ego is absent ("wo") and once with the ego present at its *perceived* state ("w"), and
blended as  q = q_wo + r * (q_w - q_wo).  The blended quantities are: own IDM acceleration, IDM acceleration after a
candidate lane change, MOBIL politeness terms (new and old follower acceleration changes) and the new follower's
acceleration in the safety criterion. Discrete choices are made on the blended quantities. r = 0 => others never see
the ego (computed without the "w" pass, so bit-exact); r = 1 => ordinary IDM/MOBIL with the ego as a vehicle; r > 1
over-reacts.

Reaction delay (dial k = react_delay): State.hist keeps the ego's (x, v, lane) for the last k+1 steps (hist[:, 0] is
current). Others perceive the ego at  x_{t-k} + k*dt*v_{t-k}  (constant-speed extrapolation of a k-step-old
observation), speed v_{t-k}, lane lane_{t-k}. Non-ego vehicles are perceived without delay. Since the branches share
history before branching, R is exactly 0 for the first k+1 observations after the branch point.

Ego action (act_dim 2): a[0] in [-1, 1] -> acceleration a[0] * ego_amax * ego_strength (m/s^2); a[1] in [-1, 1]:
|a[1]| > 0.5 -> try lane lane + sign(a[1]) (+1 = towards higher lane index) if the fixed safety rule passes (free gap
ahead > 2 m, free gap behind > 2 m + 1 s * closing speed of the follower, both against non-ego vehicles at the start of
the step after the others' lane changes, and the ego's lane-change cooldown is 0). Null action (0, 0) = keep speed,
keep lane (the ego's speed still changes if it is clamped behind its leader). design_action(u) = 2u - 1.

Lane changes complete in one step (instantaneous lateral move). To avoid two vehicles merging into the same slot from
both sides, lane changes towards higher lane index are only considered on even steps and towards lower index on odd
steps (state counter t). Each vehicle has a cooldown of `lc_cooldown` steps after a change.

Exogenous variation: acceleration noise (in the decision), lane-change incentive noise, and random slowdowns: each
step, with probability p_slow per world, one random non-ego vehicle gets its desired speed multiplied by a factor in
[slow_lo, slow_hi] for a random 10..30 steps (independent of everything the ego does).

Order within a step: (1) perceived ego from hist; (2) others decide (or use the override) from the state at the start
of the step; (3) others' lane changes applied; (4) ego lane change (safety rule vs updated lanes); (5) speeds and
positions integrated; (6) no-overlap clamp (3 passes, leaders fixed from pre-step positions in the new lanes);
(7) ring wrap; (8) slowdown timers/events, cooldowns, ego history, step counter.

Observation (rfid.core.Obs), vehicle order fixed by index, entity 0 = ego, F_DYN = 6 per vehicle:
  0 sin(2*pi*x/L), 1 cos(2*pi*x/L)   absolute ring position (not relative to the ego, so others' positions do not
                                      depend mechanically on the ego's motion)
  2 lane - 1 in {-1, 0, 1}
  3 v / 30
  4 realised acceleration / 3        ((v' - v)/dt over the last step, after mechanics)
  5 min(max(gap, 0), 50) / 50        bumper-to-bumper gap to the nearest vehicle ahead in the lane (ego included)
ent_static (B, N, 3): is_ego, v0 / 30, T / 2. glob is empty. groups = groups_for(N, 6, 0, ego_ent=True).
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
import math

import torch

from ..core import Obs, groups_for

F_DYN = 6
F_STATIC = 3
ACT_DIM = 2
INF = 1e9
GAP_CAP = 50.0
V_SCALE = 30.0
A_SCALE = 3.0


@dataclass(frozen=True)
class TrafficConfig:
    n_vehicles: int = 24          # including the ego (index 0)
    n_lanes: int = 3
    spacing: float = 30.0         # ring length per vehicle per lane (m); L = n_vehicles / n_lanes * spacing
    dt: float = 0.5
    veh_len: float = 5.0
    v_max: float = 40.0
    # dials
    reactivity: float = 1.0
    react_delay: int = 0
    ego_strength: float = 1.0
    ego_amax: float = 3.0         # ego acceleration authority at ego_strength = 1 (m/s^2)
    ego_lc_back_t: float = 1.0
    # IDM (per-vehicle ranges drawn at reset)
    v0_range: tuple = (20.0, 33.0)
    T_range: tuple = (1.0, 2.0)
    amax_range: tuple = (1.0, 2.0)
    b_range: tuple = (1.5, 2.5)
    s0: float = 2.0
    b_max: float = 9.0
    acc_noise: float = 0.3
    # MOBIL
    polite_range: tuple = (0.1, 0.5)
    lc_thresh: float = 0.2
    b_safe: float = 4.0
    lc_noise: float = 0.3
    lc_min_gap: float = 1.0
    lc_cooldown: int = 4
    # exogenous slowdowns
    p_slow: float = 0.05
    slow_lo: float = 0.2
    slow_hi: float = 0.6
    slow_dur: tuple = (10, 30)
    # objective
    obj_comfort: float = 0.1
    obj_lane: float = 0.05
    obj_collision: float = 5.0

    @property
    def ring(self) -> float:
        return self.n_vehicles / self.n_lanes * self.spacing


@dataclass
class State:
    x: torch.Tensor        # (B, N) ring position in [0, L)
    v: torch.Tensor        # (B, N) speed
    lane: torch.Tensor     # (B, N) long
    acc: torch.Tensor      # (B, N) realised acceleration over the last step
    cool: torch.Tensor     # (B, N) long, lane-change cooldown
    slow_t: torch.Tensor   # (B, N) remaining slowdown steps
    slow_f: torch.Tensor   # (B, N) desired-speed factor while slowed
    hist: torch.Tensor     # (B, k+1, 3) ego (x, v, lane), [:, 0] current
    t: torch.Tensor        # (B,) long step counter (lane-change parity)
    v0: torch.Tensor       # (B, N) static IDM params (ego: nominal values, used only for others' perception)
    T: torch.Tensor
    amax: torch.Tensor
    bdec: torch.Tensor
    polite: torch.Tensor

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
        return self.x.shape[0]


def _g(t: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather per-vehicle values t (B, N) at indices idx (B, ...)."""
    b = t.shape[0]
    return t.gather(1, idx.reshape(b, -1)).reshape(idx.shape)


class TrafficEnv:
    def __init__(self, cfg: TrafficConfig, device="cpu"):
        if cfg.react_delay < 0:
            raise ValueError("react_delay must be >= 0")
        self.cfg = cfg
        self.device = torch.device(device)
        self.L = cfg.ring
        self.n_ent = cfg.n_vehicles
        self.f_dyn = F_DYN
        self.obs_dim = self.n_ent * (F_DYN + 3)              # dynamic + static (is_ego, v0, T) per vehicle
        self.act_dim = ACT_DIM
        self.groups = groups_for(self.n_ent, F_DYN, 0, ego_ent=True, n_static=self.n_ent * 3)

    # ------------------------------------------------------------------ setup
    @staticmethod
    def _gen(seed: int) -> torch.Generator:
        g = torch.Generator(device="cpu")
        g.manual_seed(int(seed))
        return g

    def reset(self, batch: int, seed: int) -> State:
        c, g = self.cfg, self._gen(seed)
        N, nl, L = c.n_vehicles, c.n_lanes, self.L
        per = math.ceil(N / nl)
        slot = torch.arange(N)
        lane0 = slot % nl
        k = slot // nl
        # evenly spaced slots per lane with jitter and a per-lane offset, then a random vehicle -> slot assignment
        off = torch.rand(batch, nl, generator=g) * L
        jit = (torch.rand(batch, N, generator=g) - 0.5) * 0.4
        xs = (k[None] + jit) * (L / per) + off.gather(1, lane0[None].expand(batch, -1))
        perm = torch.argsort(torch.rand(batch, N, generator=g), dim=1)
        x = torch.remainder(xs.gather(1, perm), L)
        lane = lane0[None].expand(batch, -1).gather(1, perm).clone()

        def U(r):
            return r[0] + (r[1] - r[0]) * torch.rand(batch, N, generator=g)

        v0, T, amax, bdec, polite = U(c.v0_range), U(c.T_range), U(c.amax_range), U(c.b_range), U(c.polite_range)
        for t, val in ((v0, sum(c.v0_range) / 2), (T, sum(c.T_range) / 2), (amax, sum(c.amax_range) / 2),
                       (bdec, sum(c.b_range) / 2), (polite, 0.0)):
            t[:, 0] = val
        v = 8.0 + 4.0 * torch.rand(batch, N, generator=g)
        z = torch.zeros(batch, N)
        hist = torch.stack([x[:, 0], v[:, 0], lane[:, 0].float()], -1)[:, None].repeat(1, c.react_delay + 1, 1)
        s = State(x=x, v=v, lane=lane, acc=z.clone(), cool=torch.zeros(batch, N, dtype=torch.long),
                  slow_t=z.clone(), slow_f=torch.ones(batch, N), hist=hist,
                  t=torch.zeros(batch, dtype=torch.long), v0=v0, T=T, amax=amax, bdec=bdec, polite=polite)
        return s.map(lambda t: t.to(self.device))

    def sample_noise(self, batch: int, steps: int, seed: int) -> dict:
        c, g = self.cfg, self._gen(seed)
        N = c.n_vehicles
        n = dict(
            eps_acc=torch.randn(steps, batch, N, generator=g),
            eps_lc=torch.randn(steps, batch, N, generator=g),
            u_slow=torch.rand(steps, batch, generator=g),
            slow_pick=torch.rand(steps, batch, generator=g),
            slow_dur=torch.rand(steps, batch, generator=g),
            slow_fac=torch.rand(steps, batch, generator=g),
        )
        return {k: v.to(self.device) for k, v in n.items()}

    @staticmethod
    def noise_at(noise: dict, t: int) -> dict:
        return {k: v[t] for k, v in noise.items()}

    @staticmethod
    def noise_repeat(noise: dict, r: int) -> dict:
        return {k: v.repeat_interleave(r, dim=1) for k, v in noise.items()}

    def design_action(self, u: torch.Tensor) -> torch.Tensor:
        return 2.0 * u - 1.0

    def null_action(self, batch: int) -> torch.Tensor:
        return torch.zeros(batch, ACT_DIM, device=self.device)

    # -------------------------------------------------------------- geometry
    def _tables(self, x, lane, present):
        """Nearest vehicle ahead / behind of every vehicle i in every lane l, among vehicles with present[j].

        Returns lead_idx, lead_dx, fol_idx, fol_db, each (B, N, n_lanes); dx/db are centre distances in [0, L),
        INF when the lane holds no such vehicle.
        """
        c, L = self.cfg, self.L
        N = c.n_vehicles
        dx = torch.remainder(x[:, None, :] - x[:, :, None], L)                      # (B, i, j) = x_j - x_i
        db = torch.remainder(-dx, L)
        eye = torch.eye(N, dtype=torch.bool, device=x.device)
        ok = (present[:, None, :] & ~eye)[..., None]                                 # (B, i, j, 1)
        loh = torch.nn.functional.one_hot(lane, c.n_lanes).bool()[:, None, :, :]    # (B, 1, j, l)
        m = ok & loh
        lead_dx, lead_idx = torch.where(m, dx[..., None], INF).min(2)
        fol_db, fol_idx = torch.where(m, db[..., None], INF).min(2)
        return lead_idx, lead_dx, fol_idx, fol_db

    def _own_leader(self, x, lane, present):
        """Nearest present vehicle ahead in the own lane: idx, dx (B, N); dx = INF if none."""
        N = self.cfg.n_vehicles
        dx = torch.remainder(x[:, None, :] - x[:, :, None], self.L)
        eye = torch.eye(N, dtype=torch.bool, device=x.device)
        m = present[:, None, :] & ~eye & (lane[:, None, :] == lane[:, :, None])
        dx, idx = torch.where(m, dx, INF).min(2)
        return idx, dx

    def _idm(self, v, v0, T, amax, b, gap, vl, has):
        c = self.cfg
        free = (amax * (1.0 - (v / v0).pow(4))).clamp(min=-b)
        s_star = c.s0 + (v * T + v * (v - vl) / (2.0 * torch.sqrt(amax * b))).clamp(min=0.0)
        inter = torch.where(has, (s_star / gap.clamp(min=0.2)).pow(2), torch.zeros_like(v))
        return (free - amax * inter).clamp(min=-c.b_max)

    # --------------------------------------------------------------- policies
    def _perceived_ego(self, s: State):
        c = self.cfg
        h = s.hist[:, c.react_delay]
        xp = torch.remainder(h[:, 0] + c.react_delay * c.dt * h[:, 1], self.L)
        return xp, h[:, 1], h[:, 2].round().long()

    def _terms(self, s: State, x, v, tabs, d):
        """Decision quantities for every vehicle in one perception world (positions x, speeds v, neighbour tables)."""
        c = self.cfg
        lead_idx, lead_dx, fol_idx, fol_db = tabs
        lane = s.lane
        tl = (lane + d).clamp(0, c.n_lanes - 1)
        v0e = s.v0 * torch.where(s.slow_t > 0, s.slow_f, torch.ones_like(s.slow_f))

        def at(t, ln):
            return t.gather(2, ln[..., None]).squeeze(-1)

        def par(idx):
            return _g(v0e, idx), _g(s.T, idx), _g(s.amax, idx), _g(s.bdec, idx)

        me = (v, v0e, s.T, s.amax, s.bdec)
        L_ = c.veh_len
        # own lane
        li, ldx, fi, fdb = at(lead_idx, lane), at(lead_dx, lane), at(fol_idx, lane), at(fol_db, lane)
        lhas, fhas = ldx < INF / 2, fdb < INF / 2
        a_cur = self._idm(*me, ldx - L_, _g(v, li), lhas)
        # old follower: follows me now; after I leave it follows my leader
        vf = _g(v, fi)
        a_of_old = self._idm(vf, *par(fi), fdb - L_, v, fhas)
        a_of_new = self._idm(vf, *par(fi), fdb + ldx - L_, _g(v, li), lhas)
        d_of = torch.where(fhas, a_of_new - a_of_old, torch.zeros_like(v))
        # target lane
        nli, nldx, nfi, nfdb = at(lead_idx, tl), at(lead_dx, tl), at(fol_idx, tl), at(fol_db, tl)
        nlhas, nfhas = nldx < INF / 2, nfdb < INF / 2
        vnl = _g(v, nli)
        a_new = self._idm(*me, nldx - L_, vnl, nlhas)
        vnf = _g(v, nfi)
        a_nf_old = self._idm(vnf, *par(nfi), nfdb + nldx - L_, vnl, nlhas)
        a_nf_new = self._idm(vnf, *par(nfi), nfdb - L_, v, torch.ones_like(nfhas))
        d_nf = torch.where(nfhas, a_nf_new - a_nf_old, torch.zeros_like(v))
        safe_acc = torch.where(nfhas, a_nf_new, torch.zeros_like(v))
        feas = (nldx - L_ > c.lc_min_gap) & (nfdb - L_ > c.lc_min_gap)
        return dict(a_cur=a_cur, a_new=a_new, d_of=d_of, d_nf=d_nf, safe_acc=safe_acc), feas

    def others_policy(self, s: State, noise_t: dict) -> torch.Tensor:
        """Decisions of vehicles 1..N-1: (B, N-1, 2) = (acceleration m/s^2, lane change in {-1, 0, 1})."""
        c = self.cfg
        B, N = s.x.shape
        r = float(c.reactivity)
        d = torch.where(s.t % 2 == 0, 1, -1)[:, None].expand(B, N)        # parity: direction considered this step
        present = torch.ones(B, N, dtype=torch.bool, device=s.x.device)
        present[:, 0] = False
        tabs = self._tables(s.x, s.lane, present)
        q, feas = self._terms(s, s.x, s.v, tabs, d)
        if r != 0.0:
            xp, vp, lp = self._perceived_ego(s)
            xw, vw, lw = s.x.clone(), s.v.clone(), s.lane.clone()
            xw[:, 0], vw[:, 0], lw[:, 0] = xp, vp, lp
            tabs_w = self._fold_ego(tabs, xw, lw)
            qw, _ = self._terms(s, xw, vw, tabs_w, d)
            q = {k: q[k] + r * (qw[k] - q[k]) for k in q}
        tl_raw = s.lane + d
        ok = (tl_raw >= 0) & (tl_raw < c.n_lanes) & feas & (q["safe_acc"] >= -c.b_safe) & (s.cool == 0)
        inc = (q["a_new"] - q["a_cur"] + s.polite * (q["d_nf"] + q["d_of"]) - c.lc_thresh
               + c.lc_noise * noise_t["eps_lc"])
        change = ok & (inc > 0)
        acc = torch.where(change, q["a_new"], q["a_cur"]) + c.acc_noise * noise_t["eps_acc"]
        acc = torch.minimum(acc.clamp(min=-c.b_max), s.amax)
        lc = torch.where(change, d, torch.zeros_like(d)).to(acc.dtype)
        return torch.stack([acc, lc], -1)[:, 1:]

    def _fold_ego(self, tabs, xw, lw):
        """Insert the (perceived) ego, index 0, into neighbour tables computed without it."""
        lead_idx, lead_dx, fol_idx, fol_db = tabs
        L = self.L
        dxe = torch.remainder(xw[:, :1] - xw, L)[..., None]                         # (B, N, 1) ego ahead of i
        dbe = torch.remainder(xw - xw[:, :1], L)[..., None]
        lanes = torch.arange(self.cfg.n_lanes, device=xw.device)
        in_l = (lw[:, :1] == lanes[None])[:, None, :]                                # (B, 1, l)
        notself = torch.ones_like(xw, dtype=torch.bool)
        notself[:, 0] = False
        in_l = in_l & notself[..., None]
        cl = in_l & (dxe < lead_dx)
        cf = in_l & (dbe < fol_db)
        zero = torch.zeros_like(lead_idx)
        return (torch.where(cl, zero, lead_idx), torch.where(cl, dxe, lead_dx),
                torch.where(cf, zero, fol_idx), torch.where(cf, dbe, fol_db))

    # ------------------------------------------------------------------- step
    def step(self, s: State, ego_action: torch.Tensor, noise_t: dict, others_action: torch.Tensor | None = None):
        c, L = self.cfg, self.L
        B, N = s.x.shape
        dev = s.x.device
        a_e = ego_action.clamp(-1.0, 1.0)
        b = self.others_policy(s, noise_t) if others_action is None else others_action

        # (3) others' lane changes (mechanics: lane bounds, cooldown)
        lane = s.lane.clone()
        lane_o = (s.lane[:, 1:] + b[..., 1].round().long()).clamp(0, c.n_lanes - 1)
        lane[:, 1:] = lane_o
        changed = lane != s.lane

        # (4) ego lane change by the fixed safety rule against non-ego vehicles
        want = (a_e[:, 1].abs() > 0.5) & (s.cool[:, 0] == 0)
        tl = s.lane[:, 0] + torch.sign(a_e[:, 1]).long()
        want = want & (tl >= 0) & (tl < c.n_lanes)
        dx = torch.remainder(s.x - s.x[:, :1], L)                                   # others ahead of ego
        db = torch.remainder(s.x[:, :1] - s.x, L)
        m = (lane == tl[:, None])
        m[:, 0] = False
        gf, _ = torch.where(m, dx, INF).min(1)
        gb, ib = torch.where(m, db, INF).min(1)
        close = (_g(s.v, ib[:, None])[:, 0] - s.v[:, 0]).clamp(min=0)
        safe = (gf - c.veh_len > 2.0) & (gb - c.veh_len > 2.0 + c.ego_lc_back_t * close)
        ego_lc = want & safe
        lane[:, 0] = torch.where(ego_lc, tl, s.lane[:, 0])
        changed[:, 0] = ego_lc

        # (5) integration
        acc_cmd = torch.cat([(a_e[:, 0] * c.ego_amax * c.ego_strength)[:, None], b[..., 0]], 1)
        v_new = (s.v + c.dt * acc_cmd).clamp(0.0, c.v_max)
        disp = 0.5 * c.dt * (s.v + v_new)

        # (6) hard no-overlap among non-ego vehicles and for the ego as a follower (ego never pushes others)
        present = torch.ones(B, N, dtype=torch.bool, device=dev)
        present[:, 0] = False
        li, ldx = self._own_leader(s.x, lane, present)
        has = ldx < INF / 2
        ldx = torch.where(has, ldx, torch.zeros_like(ldx))
        clamped = torch.zeros(B, N, dtype=torch.bool, device=dev)
        for _ in range(3):
            room = ldx + _g(disp, li) - c.veh_len                                    # max displacement allowed
            viol = has & (disp > room)
            disp = torch.where(viol, room, disp)
            v_new = torch.where(viol, torch.minimum(v_new, _g(v_new, li)), v_new)
            clamped = clamped | viol
        x_new = torch.remainder(s.x + disp, L)
        acc_real = (v_new - s.v) / c.dt

        # ghost overlaps with the ego (others into the ego), counted only
        rel = torch.remainder(x_new - x_new[:, :1] + L / 2, L) - L / 2
        ov = (lane == lane[:, :1]) & (rel.abs() < c.veh_len)
        ov[:, 0] = False
        coll_ego = clamped[:, 0] | ov.any(1)

        # (8) bookkeeping, exogenous slowdowns, ego history
        cool = torch.where(changed, torch.full_like(s.cool, c.lc_cooldown), (s.cool - 1).clamp(min=0))
        slow_t = (s.slow_t - 1).clamp(min=0)
        ev = noise_t["u_slow"] < c.p_slow
        pick = 1 + (noise_t["slow_pick"] * (N - 1)).long().clamp(max=N - 2)
        hit = ev[:, None] & (torch.arange(N, device=dev)[None] == pick[:, None])
        dur = (c.slow_dur[0] + noise_t["slow_dur"] * (c.slow_dur[1] - c.slow_dur[0])).round()
        fac = c.slow_lo + noise_t["slow_fac"] * (c.slow_hi - c.slow_lo)
        slow_t = torch.where(hit, dur[:, None], slow_t)
        slow_f = torch.where(hit, fac[:, None], s.slow_f)
        h0 = torch.stack([x_new[:, 0], v_new[:, 0], lane[:, 0].to(x_new.dtype)], -1)[:, None]
        hist = torch.cat([h0, s.hist[:, :-1]], 1)
        nxt = replace(s, x=x_new, v=v_new, lane=lane, acc=acc_real, cool=cool, slow_t=slow_t, slow_f=slow_f,
                      hist=hist, t=s.t + 1)
        info = {"others_action": b, "ego_action": a_e, "collision_ego": coll_ego,
                "collision_others": clamped[:, 1:].any(1), "ego_lane_change": ego_lc,
                "lane_change_others": changed[:, 1:]}
        return nxt, info

    # ------------------------------------------------------------ observation
    def _gap_all(self, x, lane):
        B, N = x.shape
        present = torch.ones(B, N, dtype=torch.bool, device=x.device)
        _, ldx = self._own_leader(x, lane, present)
        return (ldx - self.cfg.veh_len).clamp(0.0, GAP_CAP)

    def observe(self, s: State) -> Obs:
        c = self.cfg
        ang = 2 * math.pi * s.x / self.L
        gap = self._gap_all(s.x, s.lane)
        ent = torch.stack([torch.sin(ang), torch.cos(ang), (s.lane - 1).to(s.x.dtype), s.v / V_SCALE,
                           s.acc / A_SCALE, gap / GAP_CAP], -1)
        is_ego = torch.zeros_like(s.x)
        is_ego[:, 0] = 1.0
        st = torch.stack([is_ego, s.v0 / V_SCALE, s.T / 2.0], -1)
        return Obs(ent, st, s.x.new_zeros(s.batch, 0))

    # ---------------------------------------------------------- flat helpers
    def _unflat(self, traj):
        e = traj[..., :self.n_ent * F_DYN].reshape(*traj.shape[:-1], self.n_ent, F_DYN)
        x = torch.remainder(torch.atan2(e[..., 0], e[..., 1]) / (2 * math.pi) * self.L, self.L)
        lane = (e[..., 2] + 1).round()
        return e, x, lane

    def objective(self, traj_flat: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Ego return over a trajectory (B, H, D) of observations after each step; higher is better.

        mean_h [ v_ego/30  -  obj_comfort * (a_ego/3)^2  -  obj_lane * |lane change|  -  obj_collision * contact ],
        contact = some vehicle in the ego's lane with centre distance < veh_len + 0.25 m (bumper contact or overlap).
        `actions` is unused (comfort is measured on the realised acceleration).
        """
        c = self.cfg
        e, x, lane = self._unflat(traj_flat)
        v = e[..., 0, 3]
        a = e[..., 0, 4]
        dl = (lane[..., 1:, 0] - lane[..., :-1, 0]).abs()
        dl = torch.cat([torch.zeros_like(dl[..., :1]), dl], -1)
        rel = torch.remainder(x - x[..., :1] + self.L / 2, self.L) - self.L / 2
        cont = ((lane == lane[..., :1]) & (rel.abs() < c.veh_len + 0.25))[..., 1:].any(-1).to(v.dtype)
        r = v - c.obj_comfort * a.pow(2) - c.obj_lane * dl - c.obj_collision * cont
        return r.mean(-1)

    def realism_stats(self, traj_flat: torch.Tensor) -> dict:
        """Samples over others (vehicles 1..N-1) from observations (B, T, D)."""
        e, x, lane = self._unflat(traj_flat)
        v = e[..., 3] * V_SCALE
        gap = e[..., 5] * GAP_CAP
        # leader speed for time-to-collision
        dx = torch.remainder(x[..., None, :] - x[..., :, None], self.L)
        N = self.n_ent
        eye = torch.eye(N, dtype=torch.bool, device=x.device)
        m = (lane[..., None, :] == lane[..., :, None]) & ~eye
        _, li = torch.where(m, dx, INF).min(-1)
        vl = v.gather(-1, li)
        closing = v - vl
        ttc_near = (gap < 0.25) | ((closing > 0.1) & (gap / closing.clamp(min=0.1) < 2.0))
        lc = (lane[:, 1:] != lane[:, :-1]).float()
        o = slice(1, None)
        return {
            "speed": v[..., o].reshape(-1),
            "headway": gap[..., o].reshape(-1),
            "accel": (e[..., 4] * A_SCALE)[..., o].reshape(-1),
            "lane_change": lc[..., o].reshape(-1),
            "near_collision": ttc_near[..., o].float().reshape(-1),
        }


def make(device="cpu", **dials) -> TrafficEnv:
    return TrafficEnv(TrafficConfig(**dials), device=device)
