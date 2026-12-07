# Reaction fidelity: design spec (single source of truth for all implementers)

## Question
When we act in a world with other actors, the effect of our action has a **direct** part (mechanics: our order walks the
book, our pulse pushes bodies, our car occupies space) and a **reaction** part (others change what they decide because of
what we did). We test (H1) whether the realism metrics used to choose learned world models predict how well a model gets the
reaction part right, (H2) whether models capture direct effects better than reaction effects, and (H3-H5) which design
factors (memory/context, objective, reaction delay, reactor strength, effect size) decide reaction fidelity.
Training data always has **randomised ego actions** (design law), so identification from confounded logs is out of scope.

## Ground truth: three branches
From a state s and noise sequence n (shared by all branches), for candidate ego plan a (P steps; null action afterwards):
- factual branch F(a): ego plays a, others decide normally.
- null branch N: ego plays the null action, others decide normally. Record others' actions o^N_t.
- frozen branch Z(a): ego plays a, but others' *decisions* are overridden with o^N_t (mechanics still apply).
Total effect T = F(a) - N. Direct effect D = Z(a) - N. Reaction effect R = T - D. All over horizon H, all observation features.
"Others' actions" = the FULL output of the others' decision rules (policy outputs), never mechanics. Decided
2026-11-20 after the first build: D is the pure-mechanics effect (all of the others' decisions held at their null-branch
values) and R is everything mediated by others' decisions, including decisions that change because our action moved
the decider's own state (e.g. an actor pushed by our pulse steers differently). Consequently R need not be 0 at
reactivity 0: the `reactivity` dial scales only how strongly others perceive and respond to the ego directly. The
domain-level share of R is reported for every dial setting.

## Package layout (`rfid/`)
- `rfid/core.py`     Obs, feature groups, Env protocol, flatten helpers  (written first; do not change signatures without
                     updating this file)
- `rfid/envs/arena.py`   Arena adapter (wraps/extends mactor.env: adds `react_delay`)
- `rfid/envs/market.py`  vectorised limit-order-book ABM
- `rfid/envs/traffic.py` vectorised multi-lane traffic
- `rfid/data.py`     log collection (design-law ego), windows, normalisation stats, caching to .pt
- `rfid/branches.py` three-branch effect sets
- `rfid/models/`     one file per family, all implementing `WorldModel`
- `rfid/eval.py`     realism metrics, effect metrics, planning regret
- `rfid/run.py`      one run = (domain, dials, family, size, ctx, seed) -> JSON
- `scripts/rfid_queue.py`  packs many runs per GPU from a job list; skips finished outputs
- `tests/test_rfid_*.py`   CPU tests, must run in < 2 min total per file

Python: torch 2.8 (CPU for tests); GPU runs used the image
`nvcr.io/nvidia/pytorch:25.11-py3`. Pure torch, no JAX, no new heavy dependencies (numpy/scipy OK).
Everything must run batched on GPU (B worlds in parallel); no Python loops over worlds or agents.

## Env protocol (see rfid/core.py)
```
env = make_env(domain, **dials)       # dials always include: reactivity (0 = others ignore us), react_delay (int >= 0,
                                      # others perceive ego-caused information k steps late), ego_strength (effect size)
s = env.reset(batch, seed)
noise = env.sample_noise(batch, steps, seed); nt = env.noise_at(noise, t); env.noise_repeat(noise, r)
s2, info = env.step(s, ego_action, nt, others_action=None)   # info["others_action"]: tensor (B, ...) of decisions
obs = env.observe(s)                  # rfid.core.Obs
env.design_action(u)                  # u ~ U[0,1]^(B, act_dim) -> randomised ego action
env.null_action(B)
env.act_dim, env.groups               # groups: dict name -> bool mask over flat obs features; must contain
                                      # "ego", "others", and may contain "global"
env.objective(traj_obs, actions)      # (B,) scalar return of the ego for planning regret, higher is better
env.realism_stats(traj_obs)           # dict name -> 1-D tensor of samples; used for distributional realism
s.repeat_interleave(r), s.clone()
```
Determinism: `step` must be a pure function of (state, action, noise_t, others_action). Same inputs -> bit-identical
outputs on the same device. Tests must check: N and F(null) identical; D + R == T; R != 0 when reactivity > 0; R share increases with
reactivity; reaction onset shifts with react_delay where the domain allows it.

## Domains (target sizes keep one run <= ~10 GPU-minutes)
- **arena**: mactor Arena, 16 actors. Direct: pulse push + repulsion. Reaction: chasers/avoiders/gatherers respond to ego.
- **market**: one asset, tick grid, L=10 levels per side. Agents (vectorised by type): market makers (quote around mid with
  inventory skew; after observing ego-caused fills/flow with delay k they widen and skew), noise traders (Poisson
  market/limit/cancel), fundamental traders (trade toward a hidden random-walk value; exogenous), momentum traders (react to
  recent signed flow including ego's). Ego action: signed market-order size in [-1,1] * ego_strength (null = 0).
  Direct = mechanical book consumption; reaction = re-quoting and flow responses. Observation (global group): depth near
  mid, mid return history, spread, signed trade imbalance; ego group: inventory, cash. Others group: aggregate
  quantities produced by others' decisions that are observable (e.g. the book's MM-quoted depth, others' signed volume).
  Objective: implementation shortfall of the ego plan (negative cost). Realism stats: 1-step return kurtosis, |r|
  autocorrelation, spread, trade-sign autocorrelation, depth.
- **traffic**: ring road, 3 lanes, ~24 vehicles; IDM longitudinal with driver reaction delay k, MOBIL-style lane changes,
  heterogeneous desired speeds, acceleration noise, random slowdowns (exogenous). Ego action: (accel, lane-change intent).
  Direct effect on others is essentially only physical (no-overlap); reaction = braking/yielding/lane changes.
  Realism stats: speed, headway, acceleration, lane-change rate, near-collision rate.

## Static features
Obs.flat() appends ent_static (types, desired speeds, node positions if put there) after ent and glob; they form
the "static" group, are constant, are visible to models as input, and are excluded from all effect metrics.
Normalisation must guard zero std (use std clamp, e.g. max(std, 1e-3), and zero deltas stay zero).

## Data
Logs: W worlds x T steps, ego follows the design law (fully randomised). Store flat obs (W,T,D), actions (W,T,A), plus
others' actions for analysis. Train/val/test worlds disjoint by seed. Normalise by train mean/std per feature (obs and
one-step delta).

## Model interface (rfid/models/base.py)
```
class WorldModel(nn.Module):
    def __init__(self, obs_dim, act_dim, ctx, size, layout=None, **kw)
    def loss(self, batch) -> (loss_tensor, dict of floats or 0-d detached tensors)
        # batch: ctx_obs (B,C,D), ctx_act (B,C,A) [action taken at each ctx step], next_obs (B,D),
        #        optionally fut_obs (B,K,D), fut_act (B,K,A) for K-step training; all normalised
    def after_step(self)  # e.g. EMA
    @torch.no_grad()
    def rollout(self, ctx_obs, ctx_act, plan, n_samples, generator=None) -> (S,B,H,D)
        # plan (B,H,A): ego actions for the H future steps; ctx_act[:, -1] is the action at the last ctx step,
        # i.e. the step whose outcome is the first predicted obs is plan[:,0]. Deterministic models return S=1.
```
Build: `rfid.models.build(family, obs_dim, act_dim, ctx, size, layout=None, **kw)`; `layout = rfid.core.layout_from_env(env)`
= dict(n_ent N, f_dyn Fd, n_glob G, n_static_ent_feats Fs, glob_static_idx) describing Obs.flat() = [ent | glob |
ent_static]. Arena: N=16, Fd=5, G=12 (stock 4 + node positions 8, static), Fs=4. Traffic: N=24, Fd=6, G=0, Fs=3.
Market: N=0, G=39. layout=None = whole vector as global features (synthetic tests; `rfid.run --flat`).
Shared entity backbone (decided 2026-11-20 after the GPU pilot showed ~zero learned effect on others with the flat
MLP(obs) time tokens): entity token i = MLP([its dynamic features over the C context steps, its static features, the
C context actions, the current action]) + index embedding; one global token = MLP([dynamic glob over C, static glob,
actions]); L pre-LN transformer layers across tokens (no temporal attention). Outputs per-entity (B,N,d) and global
(B,d) conditioning. Models predict only dynamic features; static ones are held. Families (all with per-entity heads):
`det` (MSE on standardised delta), `ar` (per-feature quantile-binned categoricals, outer edges at the 0.1%/99.9%
quantiles), `diff` (DDPM; denoiser = 2-layer transformer over noisy per-entity delta tokens + global token),
`ebm` (energy = sum over tokens of a shared residual-denoiser term from a 2-layer transformer over candidate delta
tokens; DSM; annealed Langevin), `rssm` (single recurrent latent; entity-transformer encoder with learned pooling;
per-entity decoder [h, z, static, index] -> standardised one-step delta), `jepa`/`jepa_idm` (per-entity latents from
dynamic features only; predictor = entity backbone over latents with static features and actions; per-entity SIGReg
pooled over entities; per-entity decoder on stop-grad latents; IDM on [ego pair, mean others pair, global pair]).
Sizes: s (d=64,L=2), m (d=128,L=3), l (d=256,L=4). Context C in {1,4,16}. Stochastic families: S=16 eval samples.

## Metrics (rfid/eval.py)
Realism (computed on held-out test contexts):
- `fact_nmse`: one-step teacher-forced NMSE of predicted next obs (mean of samples).
- `ade_k`: k-step open-loop error of sample mean under logged actions (k = 8).
- `dist_w1`: closed-loop rollouts (H=32) under design-law actions; for each realism stat, W1 between model and true sample
  sets / std of true; mean over stats.
Reaction fidelity (on branch sets, model effect e = mean_S rollout(plan) - mean_S rollout(null plan), same ctx):
- `total_nmse[group]` = ||e - T||^2 / ||T||^2 over group features, per horizon step and pooled.
- capture coefficients on the others group: least squares e ≈ alpha*D + beta*R (pooled over states, cands, h, features).
- `react_nmse` = ||(e - D) - R||^2 / ||R||^2 on others group (error of the model's implied reaction, given true direct).
- `*_bc` (total_nmse, total_nmse_h, react_nmse): subtract the Monte-Carlo variance of e, sum_features var_s(d_s)/S with
  d_s = paired (CRN) plan-minus-null sample difference, from the squared error before normalising (floor 0).
- Cells (h, group) whose true-effect energy is < 1e-8 x the group's mean energy over h are NaN per h and skipped by
  pooled metrics (react_nmse uses R energy).
- `rank_spearman`: Spearman between model-predicted and true objective across candidates; `regret`: true objective of the
  oracle-best candidate minus that of the model-chosen candidate, normalised by candidate spread.

## Run output (one JSON per run)
config, dataset stats (variance shares of D and R), training curve summary, all metrics, wall-clock and GPU-seconds.
