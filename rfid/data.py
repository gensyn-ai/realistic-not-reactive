"""Log collection under the design law, normalisation stats, window sampling, caching. See DESIGN.md "Data".

Batch convention (shared with rfid/models): for a window starting at log step t0 with context C,
  ctx_obs[:, t]  = o_{t0+t},           t = 0..C-1   (ctx_obs[:, -1] is the current observation)
  ctx_act[:, t]  = a_{t0+t-1}          the action that led INTO o_{t0+t} (zeros before the first logged action)
  act            = a_{t0+C-1}          the action taken at the current observation
  next_obs       = o_{t0+C}
  fut_obs (K>0)  = o_{t0+C .. t0+C+K-1}
  fut_act (K>0)  = a_{t0+C-1 .. t0+C+K-2}
Logs: obs (W, T, D), act (W, T, A) with act[:, t] taken at obs[:, t] (so obs[:, t+1] is its outcome).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import torch

NOISE_CHUNK = 128


def _gen(seed: int) -> torch.Generator:
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    return g


def design_actions(env, batch: int, steps: int, seed: int) -> torch.Tensor:
    """(steps, batch, A) design-law actions, deterministic per seed, on env.device."""
    u = torch.rand(steps, batch, env.act_dim, generator=_gen(seed))
    return env.design_action(u).to(env.device)


@torch.no_grad()
def collect(env, worlds: int, steps: int, seed: int, burn_in: int = 20, keep_state: bool = False) -> dict:
    """Run W worlds for burn_in + steps steps under design-law ego actions; record the last `steps`.

    Returns obs (W, T, D), act (W, T, A), others_action (W, T, ...) on CPU. Randomness: reset(seed), noise from
    seed + 1 + 7919 * chunk (chunks of NOISE_CHUNK steps), actions from seed + 2.
    """
    s = env.reset(worlds, seed)
    total = burn_in + steps
    acts = design_actions(env, worlds, total, seed + 2)
    obs, act, oth = [], [], []
    noise = None
    for t in range(total):
        if t % NOISE_CHUNK == 0:
            noise = env.sample_noise(worlds, min(NOISE_CHUNK, total - t), seed + 1 + 7919 * (t // NOISE_CHUNK))
        nt = env.noise_at(noise, t % NOISE_CHUNK)
        a = acts[t]
        if t >= burn_in:
            obs.append(env.observe(s).flat())
            act.append(a)
        s, info = env.step(s, a, nt)
        if t >= burn_in:
            oth.append(info["others_action"])
    out = {
        "obs": torch.stack(obs, 1).float().cpu(),
        "act": torch.stack(act, 1).float().cpu(),
        "others_action": torch.stack(oth, 1).float().cpu(),
    }
    if keep_state:
        out["final_state"] = s
    return out


def norm_stats(obs: torch.Tensor, eps: float = 1e-3) -> dict:
    """Per-feature mean/std of obs and of the one-step delta (in raw units), from (W, T, D) train logs. Std is clamped
    at `eps` so constant (static) features normalise to finite values and zero deltas stay zero."""
    x = obs.reshape(-1, obs.shape[-1]).double()
    d = (obs[:, 1:] - obs[:, :-1]).reshape(-1, obs.shape[-1]).double()
    return {
        "obs_mean": x.mean(0).float(), "obs_std": x.std(0).clamp_min(eps).float(),
        "delta_mean": d.mean(0).float(), "delta_std": d.std(0).clamp_min(eps).float(),
    }


def normalise(obs: torch.Tensor, stats: dict) -> torch.Tensor:
    return (obs - stats["obs_mean"].to(obs.device)) / stats["obs_std"].to(obs.device)


def denormalise(obs_n: torch.Tensor, stats: dict) -> torch.Tensor:
    return obs_n * stats["obs_std"].to(obs_n.device) + stats["obs_mean"].to(obs_n.device)


def normalised_deltas(obs_n: torch.Tensor, max_rows: int = 200_000, seed: int = 0) -> torch.Tensor:
    """(N, D) one-step deltas of normalised obs (what `model.fit_stats` receives), subsampled to max_rows."""
    d = (obs_n[:, 1:] - obs_n[:, :-1]).reshape(-1, obs_n.shape[-1])
    if d.shape[0] > max_rows:
        idx = torch.randperm(d.shape[0], generator=_gen(seed))[:max_rows].to(d.device)
        d = d[idx]
    return d


class Windows:
    """Window sampler over normalised logs held on one device. Pure indexing, no per-sample Python."""

    def __init__(self, obs_n: torch.Tensor, act: torch.Tensor, device="cpu"):
        self.obs = obs_n.to(device)
        self.act = act.to(device)
        W, T, A = act.shape
        self.act_pad = torch.cat([torch.zeros(W, 1, A, device=device, dtype=act.dtype), self.act], 1)  # [:, t] = a_{t-1}
        self.W, self.T = W, T
        self.device = torch.device(device)

    def max_start(self, C: int, K: int = 0) -> int:
        """Largest valid t0 (inclusive)."""
        return self.T - C - max(K, 1)

    def at(self, w: torch.Tensor, t0: torch.Tensor, C: int, K: int = 0) -> dict:
        w, t0 = w.to(self.device), t0.to(self.device)
        ar = torch.arange(C, device=self.device)
        ti = t0[:, None] + ar                                     # (B, C)
        wi = w[:, None]
        b = {
            "ctx_obs": self.obs[wi, ti],
            "ctx_act": self.act_pad[wi, ti],                     # a_{t-1}
            "act": self.act[w, t0 + C - 1],
            "next_obs": self.obs[w, t0 + C],
        }
        if K > 0:
            fk = t0[:, None] + C + torch.arange(K, device=self.device)
            b["fut_obs"] = self.obs[wi, fk]
            b["fut_act"] = self.act[wi, fk - 1]
        return b

    def sample(self, batch: int, C: int, K: int = 0, generator: torch.Generator | None = None) -> dict:
        hi = self.max_start(C, K) + 1
        if hi <= 0:
            raise ValueError("logs too short for this window")
        w = torch.randint(0, self.W, (batch,), generator=generator)
        t0 = torch.randint(0, hi, (batch,), generator=generator)
        return self.at(w, t0, C, K)

    def grid(self, n: int, C: int, K: int = 0, seed: int = 0) -> dict:
        """A fixed set of n windows (deterministic), e.g. for validation / test metrics."""
        g = _gen(seed)
        return self.sample(n, C, K, generator=g)


# ------------------------------------------------------------------ caching
def dials_hash(domain: str, dials: dict, extra: dict | None = None) -> str:
    key = json.dumps({"domain": domain, "dials": dials, "extra": extra or {}}, sort_keys=True, default=str)
    return hashlib.sha1(key.encode()).hexdigest()[:10]


def cache_path(cache_dir, domain: str, dials: dict, seed: int, extra: dict | None = None) -> Path:
    return Path(cache_dir) / f"{domain}_{dials_hash(domain, dials, extra)}_{seed}.pt"


def cached(path: Path | None, build):
    """Load `path` if it exists, else build() and save atomically (CPU tensors)."""
    if path is not None and Path(path).exists():
        try:
            return torch.load(path, map_location="cpu", weights_only=False)
        except Exception:
            pass
    obj = build()
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".tmp{os.getpid()}")      # not the (seeded) torch RNG: concurrent runs collided
        torch.save(obj, tmp)
        tmp.replace(path)
    return obj


def build_dataset(env, seed: int, worlds: int, steps: int, val_worlds: int, test_worlds: int, burn_in: int = 20) -> dict:
    """Train / val / test logs from disjoint seeds, plus train normalisation stats (raw units, CPU)."""
    base = 1_000_003 * (int(seed) + 1)
    tr = collect(env, worlds, steps, base + 11, burn_in)
    va = collect(env, val_worlds, steps, base + 23, burn_in)
    te = collect(env, test_worlds, steps, base + 37, burn_in)
    return {"train": tr, "val": va, "test": te, "stats": norm_stats(tr["obs"])}
