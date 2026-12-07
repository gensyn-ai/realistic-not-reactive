"""Market: a vectorised limit-order-book agent-based market for one asset (see DESIGN.md, "market").

Book
  Level-aggregated depth on a tick grid of 2L price slots around an integer reference price `ref` (ticks, offset from
  an arbitrary base price p0). Slot k in 0..2L-1 has price ref - L + 0.5 + k: slots k < L hold bids (k = L-1 is
  ref - 0.5), slots k >= L hold asks (k = L is ref + 0.5). After every step the grid is re-centred on the new mid
  (ref <- floor(mid + 0.5)); depth that leaves the window is dropped and new far slots are filled with `fill_depth`.
  Depth below `dust` lots is removed. There are no per-order queues.

Agent types (aggregated; decisions are vectorised over worlds and loop only over the fixed set of types)
  market makers   quote around the actual current mid plus a skew c: add depth at slots at least `delta` ticks from
                  that centre and pull a fraction of depth inside it. delta widens with perceived volatility and
                  |flow|; c skews against the perceived MM inventory proxy and toward the perceived signed flow.
  noise traders   Poisson limit orders (flat profile), level-dependent cancellations, Poisson market buys/sells whose
                  intensity is scaled by a hidden exogenous log-activity AR(1) (volatility clustering, fat tails).
  fundamentalists standing limit orders at absolute prices around a hidden random-walk value v (asks above v, bids
                  below, density rising with distance: latent liquidity, gives concave impact), plus market orders
                  toward v when the perceived price differs from it. v is exogenous and shared by all branches.
  momentum        market orders in the direction of the perceived signed-flow EMA (the tape includes the ego's flow).

Reaction convention (DESIGN.md "Ground truth"): the frozen branch holds the FULL output of all others' decision rules
at the null-branch values, at the same absolute prices. So D is pure mechanics (the ego's order walking the book,
the book left behind) and R is everything mediated by others' decisions, including MMs re-centring their quotes on a
mid our order moved mechanically. Hence R != 0 even at reactivity = 0.

Signals and the reactivity / react_delay dials
  Beyond the actual mid used for quote placement, decision rules read a 4-vector of public signals
  S = (mid, flow EMA, MM inventory proxy, |dmid| EMA). The state carries a hidden *shadow market*: the same market
  (same exogenous noise and agents) in which the ego never traded since reset, evolved with its own decisions.
  D_t = S_real_t - S_shadow_t is the ego-caused part of the signals (incl. earlier ego-caused reactions). Real others
  perceive      S_perc_t = S_shadow_t + reactivity * D_{t - react_delay}
  i.e. reactivity scales how strongly ego-caused information (flow, fills/inventory, volatility, price for the
  fundamentalists' market orders) is perceived, and react_delay = k delays it by k steps (the exogenous part is always
  current). reactivity = 1, k = 0 gives S_perc = S_real. If the branch state has D = 0 in its buffer (e.g. reached with
  null ego actions), R(reactivity=r) - R(reactivity=0) is exactly 0 for the first k+1 observations after the branch
  point; with ego actions before the branch point, pre-branch ego-caused information also interacts with re-centring.

Others' action (info["others_action"], shape (B, 8L + 5); the override replaces exactly this)
  [0]              anchor: the reference price of the grid the decisions were made on (absolute placement)
  [1, 1+2L)        cancel fraction per slot (noise + MM pulls, combined 1 - (1-c_n)(1-c_mm))
  [1+2L, 1+4L)     MM limit depth added per slot
  [1+4L, 1+6L)     noise-trader limit depth added per slot
  [1+6L, 1+8L)     fundamentalists' limit depth added per slot
  1+8L + 0..3      market orders: noise buy (>=0), noise sell (>=0), fundamental (signed), momentum (signed)
  Slot decisions are mapped onto the current grid by price (`_realign`); a placement that is out of the window or on
  the wrong side of the current reference is void (no marketable limit orders); uncovered slots get the default noise
  cancellation. Without an override anchor == ref, so this is the identity.

Order within a step (fixed)
  1. decisions from the state (real world: perceived signals; shadow: its own) unless overridden; realign by price
  2. cancellations (multiply depth by 1 - cancel) 3. limit additions 4. dust removal
  5. market orders: all buys (ego + others) form one aggregate buy that walks the asks from the touch, all sells one
     aggregate sell that walks the bids; buys and sells do not interact; participants of one side share the batch
     VWAP pro rata; quantity beyond the window fills one tick beyond the last slot
  6. dust removal, re-centre (shift + fill)  7. update ego cash/inventory, signals, hidden value/activity, histories.

Ego action: act_dim = 1, a in [-1, 1]; signed market order of a * ego_strength * ego_base lots. null = 0.

Observation glob (D = 39), all in raw env units (models normalise):
   0..9   bid depth at ref-0.5-i (/depth_scale)            others
  10..19  ask depth at ref+0.5+i (/depth_scale)            others
  20..27  mid change history in ticks, latest first        global   (1 tick ~ 1/p0 = 10 bp return)
  28      spread (ticks)                                   global
  29      mid - ref (ticks, in {-0.5, 0})                  global
  30      tape signed-flow EMA (/vol_scale)                global   (public; includes ego flow)
  31      |dmid| EMA (ticks)                               global
  32      others' signed MO volume last step (/vol_scale)  others
  33,34   others' buy / sell MO volume last step           others
  35      ego signed volume last step (/vol_scale)         ego
  36      ego trade MtM at step end q*(mid_after - vwap) (/vol_scale, tick-lots)   ego
  37      ego inventory (/inv_scale)                       ego
  38      ego cash in tick-lots relative to p0 (/cash_scale)  ego
  Quoted depth is in "others": it is the stock of others' limit decisions; the ego only removes it mechanically.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import math

import torch

from ..core import Obs, groups_for

N_SIG = 4          # mid, flow EMA, MM inventory proxy, |dmid| EMA
N_HIST = 8
# glob feature indices
F_BID, F_ASK, F_DM, F_SPREAD, F_MIDOFF, F_FLOW, F_VOL = 0, 10, 20, 28, 29, 30, 31
F_OSIGNED, F_OBUY, F_OSELL, F_EGOVOL, F_EGOPNL, F_INV, F_CASH = 32, 33, 34, 35, 36, 37, 38
OBS_DIM = 39


@dataclass(frozen=True)
class MarketConfig:
    # dials
    reactivity: float = 1.0
    react_delay: int = 0
    ego_strength: float = 1.0
    # book
    L: int = 10
    p0: float = 1000.0            # base price in ticks (only used to express returns; prices are offsets from p0)
    fill_depth: float = 6.0       # depth of slots entering the window at the far end
    dust: float = 0.05
    warmup: int = 200             # null-ego steps run inside reset
    # market makers
    mm_rate: float = 0.6          # depth added per slot per step at full weight
    mm_decay: float = 4.0         # placement decays with distance beyond the half-spread (ticks)
    mm_delta0: float = 0.3        # base half-spread (ticks)
    mm_vol: float = 0.3           # widening per tick of |dmid| EMA
    mm_flow: float = 0.05         # widening per lot of |flow EMA|
    mm_inv: float = 0.04          # centre skew per lot of inventory proxy (short -> quotes up)
    mm_lean: float = 0.1         # centre skew per lot of flow EMA (toward the flow)
    mm_pull: float = 0.6          # fraction pulled per step inside the desired half-spread
    mm_tau: float = 0.25          # softness of the half-spread edge
    # noise traders
    nz_limit_rate: float = 0.15   # Poisson limit orders (lots) per slot per step
    nz_cancel: float = 0.05       # cancel fraction at the touch; decays with distance
    nz_cancel_len: float = 3.0
    nz_mo_rate: float = 0.5       # Poisson market orders per side per step
    nz_mo_size: float = 1.5       # mean size (lots), lognormal
    nz_mo_sig: float = 1.2
    act_rho: float = 0.98         # exogenous log-activity AR(1) scaling noise-trader market-order flow
    act_sigma: float = 0.9        # its stationary std
    # fundamentalists
    fd_size: float = 1.5
    fd_scale: float = 8.0         # ticks of mispricing for half-saturation
    fd_prob: float = 0.4
    fd_lim_rate: float = 0.15      # latent liquidity: limit depth per slot per tick of distance beyond the value
    fd_lim_cap: float = 2.0       # cap per slot per step
    v_sigma: float = 0.25         # hidden value random walk (ticks / step)
    v_jump_prob: float = 0.01
    v_jump_size: float = 6.0
    # momentum
    mo_size: float = 1.5
    mo_scale: float = 2.0
    mo_prob: float = 0.4
    # signals
    rho_flow: float = 0.7
    rho_inv: float = 0.95
    rho_vol: float = 0.9
    # ego
    ego_base: float = 4.0
    # observation scales
    depth_scale: float = 5.0
    vol_scale: float = 5.0
    inv_scale: float = 20.0
    cash_scale: float = 200.0

    @property
    def n_others_action(self) -> int:
        return 8 * self.L + 5


@dataclass
class State:
    book: torch.Tensor    # (B, 2, 2L) depth per slot; world 0 = real, 1 = shadow
    ref: torch.Tensor     # (B, 2) integer-valued reference price (ticks offset from p0)
    sig: torch.Tensor     # (B, 2, N_SIG) public signals per world
    dbuf: torch.Tensor    # (B, K+1, N_SIG) ego-caused signal part D_t, D_{t-1}, ..., D_{t-K}
    v: torch.Tensor       # (B,) hidden fundamental value (shared)
    act: torch.Tensor     # (B,) hidden log-activity of noise traders (shared, exogenous)
    spread: torch.Tensor  # (B, 2)
    dmh: torch.Tensor     # (B, N_HIST) real mid changes, latest first
    last: torch.Tensor    # (B, 5) real: others signed, others buy, others sell, ego signed, ego trade MtM
    inv: torch.Tensor     # (B,)
    cash: torch.Tensor    # (B,)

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
        return self.book.shape[0]

    @property
    def mid(self) -> torch.Tensor:
        """(B,) real mid price (ticks offset from p0)."""
        return self.sig[:, 0, 0]


class MarketEnv:
    act_dim = 1

    def __init__(self, cfg: MarketConfig, device="cpu"):
        assert cfg.react_delay >= 0 and 0.0 <= cfg.reactivity
        self.cfg = cfg
        self.device = torch.device(device)
        L = cfg.L
        k = torch.arange(2 * L, dtype=torch.float32)
        self._off = k - L + 0.5                                  # slot price - ref
        self._dist = self._off.abs()                             # distance from ref
        self._is_ask = k >= L
        self._sgn = torch.where(self._is_ask, 1.0, -1.0)         # +1 ask, -1 bid
        self._nz_cancel = cfg.nz_cancel / (1.0 + (self._dist - 0.5) / cfg.nz_cancel_len)
        self._fill = torch.full((L,), cfg.fill_depth)
        self._idx = torch.arange(L)
        for name in ("_off", "_dist", "_is_ask", "_sgn", "_nz_cancel", "_fill", "_idx"):
            setattr(self, name, getattr(self, name).to(self.device))
        self.groups = groups_for(0, 0, OBS_DIM, False, extra={
            "ego": [F_EGOVOL, F_EGOPNL, F_INV, F_CASH],
            "others": list(range(F_BID, F_ASK + L)) + [F_OSIGNED, F_OBUY, F_OSELL],
        })

    # ------------------------------------------------------------------ setup
    @staticmethod
    def _gen(seed: int) -> torch.Generator:
        g = torch.Generator(device="cpu")
        g.manual_seed(int(seed))
        return g

    def reset(self, batch: int, seed: int) -> State:
        """Symmetric initial book, then `warmup` steps with the null ego action (pure function of seed)."""
        c, L, dev = self.cfg, self.cfg.L, self.device
        steady = (c.nz_limit_rate / self._nz_cancel).clamp(max=3 * c.fill_depth)
        book = steady.expand(batch, 2, 2 * L).clone()
        z2 = torch.zeros(batch, 2, device=dev)
        s = State(book=book, ref=z2.clone(), sig=torch.zeros(batch, 2, N_SIG, device=dev),
                  dbuf=torch.zeros(batch, c.react_delay + 1, N_SIG, device=dev), v=torch.zeros(batch, device=dev),
                  act=torch.zeros(batch, device=dev),
                  spread=torch.ones(batch, 2, device=dev), dmh=torch.zeros(batch, N_HIST, device=dev),
                  last=torch.zeros(batch, 5, device=dev), inv=torch.zeros(batch, device=dev),
                  cash=torch.zeros(batch, device=dev))
        if c.warmup:
            noise = self.sample_noise(batch, c.warmup, seed * 7919 + 104729)
            null = self.null_action(batch)
            for t in range(c.warmup):
                s, _ = self.step(s, null, self.noise_at(noise, t))
        return s

    def sample_noise(self, batch: int, steps: int, seed: int) -> dict:
        """All randomness for `steps` steps, leading dims (T, B). Shared by the real and the shadow market."""
        c, g, L = self.cfg, self._gen(seed), self.cfg.L
        T, B = steps, batch
        lim = torch.poisson(torch.full((T, B, 2 * L), c.nz_limit_rate), generator=g)
        nb = torch.poisson(torch.full((T, B, 2), c.nz_mo_rate), generator=g)
        mu = math.log(c.nz_mo_size) - 0.5 * c.nz_mo_sig ** 2
        sz = torch.exp(mu + c.nz_mo_sig * torch.randn(T, B, 2, generator=g))
        n = dict(
            nz_lim=lim,
            nz_mo=nb * sz,                                    # (T, B, 2) noise buy, sell volume
            u_part=torch.rand(T, B, 2, generator=g),          # fundamental, momentum participation
            eps_size=torch.randn(T, B, 2, generator=g),
            eps_v=torch.randn(T, B, generator=g),
            eps_act=torch.randn(T, B, generator=g),
            u_jump=torch.rand(T, B, generator=g),
            eps_jump=torch.randn(T, B, generator=g),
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
        return torch.zeros(batch, 1, device=self.device)

    # --------------------------------------------------------------- policies
    def perceived(self, s: State) -> torch.Tensor:
        """(B, 2, N_SIG): signals the real (0) and shadow (1) others decide on."""
        c = self.cfg
        sh = s.sig[:, 1]
        real = sh if c.reactivity == 0 else sh + c.reactivity * s.dbuf[:, c.react_delay]
        return torch.stack([real, sh], dim=1)

    def decide(self, s: State, nt: dict) -> torch.Tensor:
        """Others' decisions (B, W, 8L+5) for both worlds; see the module docstring for the layout.

        Placements are expressed on the deciding world's current grid, whose reference price is the first entry
        (anchor), so they denote absolute prices. MMs quote around the world's actual mid (re-centring is a decision);
        their half-spread / skew, the fundamentalists' market orders and the momentum traders use perceived signals.
        """
        c = self.cfg
        sp = self.perceived(s)
        pmid, flow, inv, vol = sp.unbind(-1)                                 # (B, W) perceived
        midoff = (s.sig[..., 0] - s.ref)[..., None]                          # actual mid - ref (B, W, 1)
        # market makers: half-spread and centre skew (centre relative to ref)
        delta = c.mm_delta0 + c.mm_vol * vol + c.mm_flow * flow.abs()
        centre = midoff - c.mm_inv * inv[..., None] + c.mm_lean * flow[..., None]
        e = self._sgn * (self._off - centre)                                 # distance from the MM centre
        x = e - delta[..., None]
        add_mm = c.mm_rate * torch.sigmoid(x / c.mm_tau) * torch.exp(-x.clamp(min=0) / c.mm_decay)
        pull = c.mm_pull * torch.sigmoid(-x / c.mm_tau)
        cancel = 1.0 - (1.0 - self._nz_cancel) * (1.0 - pull)
        add_nz = nt["nz_lim"][:, None, :].expand_as(add_mm)
        # fundamentalists' standing limit orders: asks above the value, bids below, density rising with distance
        rel_v = (s.ref - s.v[:, None])[..., None] + self._off                # slot price - value
        add_fd = (c.fd_lim_rate * self._sgn * rel_v).clamp(0.0, c.fd_lim_cap)
        # market orders
        nz_mo = (nt["nz_mo"] * torch.exp(s.act)[:, None])[:, None, :].expand(-1, sp.shape[1], -1)  # (B, W, 2)
        part = (nt["u_part"] < torch.tensor([c.fd_prob, c.mo_prob], device=sp.device)).float()
        size = (1.0 + 0.3 * nt["eps_size"]).clamp(min=0.0) * part            # (B, 2)
        fd = c.fd_size * torch.tanh((s.v[:, None] - pmid) / c.fd_scale) * size[:, None, 0]
        mo = c.mo_size * torch.tanh(flow / c.mo_scale) * size[:, None, 1]
        return torch.cat([s.ref[..., None], cancel, add_mm, add_nz, add_fd, nz_mo, fd[..., None], mo[..., None]],
                         dim=-1)

    def _realign(self, dec: torch.Tensor, ref: torch.Tensor):
        """Map slot decisions from their anchor grid onto the grid at `ref` (identity when anchor == ref).

        Placements that fall outside the window or on the wrong side of the current reference are void (a bid at or
        above the current reference would be marketable; marketable limit orders are not modelled). Slots not covered
        by the decided window get the default noise cancellation profile.
        """
        L = self.cfg.L
        shift = (dec[..., 0] - ref).round().long()[..., None]                # (B, W, 1)
        j = torch.arange(2 * L, device=dec.device)
        src = j - shift
        valid = (src >= 0) & (src < 2 * L)
        srcc = src.clamp(0, 2 * L - 1)
        same_side = (srcc < L) == (j < L)
        slots = dec[..., 1:1 + 8 * L].reshape(*dec.shape[:-1], 4, 2 * L)
        g = slots.gather(-1, srcc[..., None, :].expand_as(slots))
        cancel = torch.where(valid, g[..., 0, :], self._nz_cancel)
        adds = torch.where((valid & same_side)[..., None, :], g[..., 1:, :], torch.zeros_like(g[..., 1:, :]))
        return cancel, adds.sum(-2)

    # ------------------------------------------------------------------- step
    def _best(self, book: torch.Tensor, ref: torch.Tensor):
        L = self.cfg.L
        live = book > 0
        kb = torch.where(live[..., :L], self._idx, -1).amax(-1).float()
        ka = torch.where(live[..., L:], self._idx, L).amin(-1).float()
        return ref - L + 0.5 + kb, ref + 0.5 + ka

    def _walk(self, side: torch.Tensor, q: torch.Tensor):
        """Consume q (B, W) from side depth (B, W, L) ordered from the touch. Returns (depth left, taken per slot)."""
        cum = side.cumsum(-1)
        taken = torch.minimum((q[..., None] - (cum - side)).clamp(min=0.0), side)
        return side - taken, taken

    def step(self, s: State, ego_action: torch.Tensor, noise_t: dict, others_action: torch.Tensor | None = None):
        c, L = self.cfg, self.cfg.L
        B = s.batch
        a = ego_action[:, 0].clamp(-1.0, 1.0)
        q_ego = a * c.ego_strength * c.ego_base                              # (B,)

        # 1. decisions
        dec = self.decide(s, noise_t)                                        # (B, 2, K)
        if others_action is not None:
            dec = torch.cat([others_action[:, None, :].to(dec.dtype), dec[:, 1:]], dim=1)
        cancel, add = self._realign(dec, s.ref)
        nzb, nzs, fd, mo = dec[..., 1 + 8 * L:].unbind(-1)                   # (B, 2)

        # 2-4. cancellations, additions, dust
        book = s.book * (1.0 - cancel.clamp(0.0, 1.0)) + add.clamp(min=0.0)
        book = torch.where(book < c.dust, torch.zeros_like(book), book)

        # 5. market orders
        egoq = torch.stack([q_ego, torch.zeros_like(q_ego)], dim=1)          # shadow ego never trades
        o_buy = nzb + fd.clamp(min=0) + mo.clamp(min=0)
        o_sell = nzs + (-fd).clamp(min=0) + (-mo).clamp(min=0)
        qb = o_buy + egoq.clamp(min=0)
        qs = o_sell + (-egoq).clamp(min=0)
        price = s.ref[..., None] + self._off                                 # (B, 2, 2L)
        asks, ta = self._walk(book[..., L:], qb)
        bids_r, tb = self._walk(book[..., :L].flip(-1), qs)
        rem_b = (qb - ta.sum(-1)).clamp(min=0)
        rem_s = (qs - tb.sum(-1)).clamp(min=0)
        cost_b = (ta * price[..., L:]).sum(-1) + rem_b * (s.ref + L + 0.5)
        cost_s = (tb * price[..., :L].flip(-1)).sum(-1) + rem_s * (s.ref - L - 0.5)
        vwap_b = cost_b / qb.clamp(min=1e-9)
        vwap_s = cost_s / qs.clamp(min=1e-9)
        book = torch.cat([bids_r.flip(-1), asks], dim=-1)
        book = torch.where(book < c.dust, torch.zeros_like(book), book)

        # 6. re-centre
        bb, ba = self._best(book, s.ref)
        shift = (torch.floor((bb + ba) / 2 + 0.5) - s.ref).clamp(-L, L)
        ref = s.ref + shift
        sh = shift.long()[..., None]
        k = torch.arange(2 * L, device=book.device)
        src = k + sh                                                         # (B, 2, 2L) source slot
        padded = torch.cat([self._fill.expand(B, 2, L), book, self._fill.expand(B, 2, L)], dim=-1)
        book = padded.gather(-1, src + L)
        cross = (src >= L) != (k >= L)                                       # in-window slot that changed side
        cross = cross & (src >= 0) & (src < 2 * L)
        book = torch.where(cross, torch.zeros_like(book), book)
        bb, ba = self._best(book, ref)
        mid = (bb + ba) / 2
        spread = ba - bb

        # 7. bookkeeping
        dmid = mid - s.sig[..., 0]
        flow = qb - qs
        sig = torch.stack([
            mid,
            c.rho_flow * s.sig[..., 1] + (1 - c.rho_flow) * flow,
            c.rho_inv * s.sig[..., 2] - flow,
            c.rho_vol * s.sig[..., 3] + (1 - c.rho_vol) * dmid.abs(),
        ], dim=-1)
        d_new = sig[:, 0] - sig[:, 1]
        dbuf = torch.cat([d_new[:, None], s.dbuf[:, :-1]], dim=1)
        jump = (noise_t["u_jump"] < c.v_jump_prob).float() * c.v_jump_size * noise_t["eps_jump"]
        v = s.v + c.v_sigma * noise_t["eps_v"] + jump
        act = c.act_rho * s.act + c.act_sigma * math.sqrt(1 - c.act_rho ** 2) * noise_t["eps_act"]

        vw = torch.where(q_ego >= 0, vwap_b[:, 0], vwap_s[:, 0])
        cash = s.cash - q_ego * vw
        inv = s.inv + q_ego
        pnl = q_ego * (mid[:, 0] - vw)
        ob, os_ = o_buy[:, 0], o_sell[:, 0]
        last = torch.stack([ob - os_, ob, os_, q_ego, pnl], dim=-1)
        dmh = torch.cat([dmid[:, :1], s.dmh[:, :-1]], dim=1)
        nxt = State(book=book, ref=ref, sig=sig, dbuf=dbuf, v=v, act=act, spread=spread, dmh=dmh, last=last, inv=inv,
                    cash=cash)
        return nxt, {"others_action": dec[:, 0], "ego_action": a[:, None], "ego_vwap": vw}

    # ------------------------------------------------------------ observation
    def observe(self, s: State) -> Obs:
        c, L = self.cfg, self.cfg.L
        B = s.batch
        book = s.book[:, 0]
        mid = s.sig[:, 0, 0]
        glob = torch.cat([
            book[:, :L].flip(-1) / c.depth_scale,
            book[:, L:] / c.depth_scale,
            s.dmh,
            s.spread[:, :1],
            (mid - s.ref[:, 0])[:, None],
            s.sig[:, 0, 1:2] / c.vol_scale,
            s.sig[:, 0, 3:4],
            s.last[:, :4] / c.vol_scale,
            s.last[:, 4:5] / c.vol_scale,
            (s.inv / c.inv_scale)[:, None],
            (s.cash / c.cash_scale)[:, None],
        ], dim=-1)
        z = torch.zeros(B, 0, 0, device=glob.device)
        return Obs(ent=z, ent_static=z.clone(), glob=glob)

    # --------------------------------------------------------- task metrics
    def objective(self, traj_flat: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """(B,) higher is better, in tick-lots: -implementation shortfall + mark-to-market at the horizon end

            J = sum_t q_t (mid_H - vwap_t) = sum_t pnl_t + sum_t q_t * sum_{s > t} dmid_s

        with q_t = a_t * ego_strength * ego_base, pnl_t = q_t (mid_{t+1} - vwap_t) (feature 36) and dmid (feature 20).
        Equals the change of the ego's marked-to-market wealth caused by the plan's own trades (the arrival price
        cancels). traj_flat: (..., H, D) observations after each plan step; actions: (..., H, 1).
        """
        c = self.cfg
        q = actions[..., 0] * c.ego_strength * c.ego_base
        pnl = traj_flat[..., F_EGOPNL] * c.vol_scale
        dm = traj_flat[..., F_DM]
        after = dm.flip(-1).cumsum(-1).flip(-1) - dm                         # sum_{s > t} dmid_s
        return (pnl + q * after).sum(-1)

    def realism_stats(self, traj_flat: torch.Tensor) -> dict:
        """traj_flat (B, T, D) -> dict of 1-D samples."""
        L = self.cfg.L
        r = traj_flat[..., F_DM]
        ar = r.abs()
        sgn = torch.sign(traj_flat[..., F_OSIGNED])
        bid = traj_flat[..., F_BID:F_BID + L]
        ask = traj_flat[..., F_ASK:F_ASK + L]

        def touch(d):
            i = (d > 0).float().argmax(-1, keepdim=True)
            return d.gather(-1, i).squeeze(-1)

        return {
            "ret": r.reshape(-1),
            "absret_lag1": (ar[:, 1:] * ar[:, :-1]).reshape(-1),
            "spread": traj_flat[..., F_SPREAD].reshape(-1),
            "sign_lag1": (sgn[:, 1:] * sgn[:, :-1]).reshape(-1),
            "touch_depth": torch.cat([touch(bid).reshape(-1), touch(ask).reshape(-1)]),
        }


def make(device="cpu", **dials) -> MarketEnv:
    return MarketEnv(MarketConfig(**dials), device=device)
