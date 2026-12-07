"""One run = (domain, dials, family, size, ctx, seed) -> JSON. See DESIGN.md.

  python -m rfid.run --domain arena --dials reactivity=1,react_delay=0 --family det --size m --ctx 4 --seed 0 \
      --steps 20000 --batch 256 --out results/rfid/runs/x.json

Data (train/val/test logs, branch set, closed-loop realism set) is cached per (domain, dials, data config, seed) under
--cache-dir; branch/realism contexts are built with C_max = max(16, ctx) and sliced, so all ctx share one cache file.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

from .branches import effect_shares, make_branch_set, make_rollout_set
from .core import layout_from_env, make_env
from .data import Windows, build_dataset, cache_path, cached, normalise, normalised_deltas
from .eval import evaluate

DATA_VERSION = 1


def parse_dials(s: str) -> dict:
    out = {}
    for part in filter(None, (p.strip() for p in (s or "").split(","))):
        k, v = part.split("=", 1)
        k, v = k.strip(), v.strip()
        if v.lower() in ("true", "false"):
            out[k] = v.lower() == "true"
            continue
        try:
            out[k] = int(v)
        except ValueError:
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = p.add_argument
    a("--domain", default="arena")
    a("--dials", default="", help="comma-separated k=v, e.g. reactivity=1,react_delay=2")
    a("--family", default="det")
    a("--size", default="m")
    a("--ctx", type=int, default=4)
    a("--seed", type=int, default=0)
    a("--out", default=None, help="output JSON (required unless --data-only)")
    a("--data-only", action="store_true", help="build/cache the dataset and exit (pre-warm the cache)")
    # training
    a("--steps", type=int, default=20000)
    a("--batch", type=int, default=256)
    a("--lr", type=float, default=3e-4)
    a("--wd", type=float, default=0.01)
    a("--warmup", type=float, default=0.03, help="warmup fraction of steps")
    a("--min-lr-frac", type=float, default=0.05)
    a("--grad-clip", type=float, default=1.0)
    a("--fut-k", type=int, default=0, help="K future steps in each batch (max with model.fut_k if defined)")
    a("--n-select", type=int, default=4, help="validation checks for checkpoint selection")
    a("--val-windows", type=int, default=2048)
    a("--model-kw", default="{}", help="JSON dict passed to build()")
    a("--flat", action="store_true", help="no entity layout (whole observation = one global token)")
    # data
    a("--worlds", type=int, default=512)
    a("--log-steps", type=int, default=200)
    a("--burn-in", type=int, default=20)
    a("--val-worlds", type=int, default=64)
    a("--test-worlds", type=int, default=128)
    # evaluation
    a("--eval-states", type=int, default=256)
    a("--n-cand", type=int, default=8)
    a("--plan-len", type=int, default=4)
    a("--horizon", type=int, default=16)
    a("--realism-states", type=int, default=256)
    a("--realism-h", type=int, default=32)
    a("--test-windows", type=int, default=4096)
    a("--ade-k", type=int, default=8)
    a("--samples", type=int, default=16, help="samples per rollout for stochastic families")
    a("--eval-chunk", type=int, default=1024)
    # system
    a("--device", default="auto")
    a("--amp", default="auto", choices=["auto", "on", "off"])
    a("--cache-dir", default="results/rfid/cache")
    a("--no-cache", action="store_true")
    return p.parse_args(argv)


def lr_lambda(steps, warmup_frac, min_frac):
    w = max(1, int(steps * warmup_frac))

    def f(i):
        if i < w:
            return (i + 1) / w
        x = min(1.0, (i - w) / max(1, steps - w))
        return min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * x))
    return f


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def load_data(args, env, dials, dev):
    extra = dict(v=DATA_VERSION, worlds=args.worlds, log_steps=args.log_steps, burn_in=args.burn_in,
                 val_worlds=args.val_worlds, test_worlds=args.test_worlds, eval_states=args.eval_states,
                 n_cand=args.n_cand, plan_len=args.plan_len, horizon=args.horizon,
                 realism_states=args.realism_states, realism_h=args.realism_h, cmax=max(16, args.ctx))
    path = None if args.no_cache else cache_path(args.cache_dir, args.domain, dials, args.seed, extra)
    cmax, bburn = extra["cmax"], max(40, extra["cmax"])
    base = 1_000_003 * (args.seed + 1)

    def build():
        d = build_dataset(env, args.seed, args.worlds, args.log_steps, args.val_worlds, args.test_worlds,
                          args.burn_in)
        d["bset"] = make_branch_set(env, args.eval_states, args.n_cand, args.plan_len, args.horizon, cmax,
                                    base + 101, burn_in=bburn)
        d["rset"] = make_rollout_set(env, args.realism_states, args.realism_h, cmax, base + 211, burn_in=bburn)
        d["extra"] = extra
        return d

    hit = path is not None and path.exists()
    data = cached(path, build)
    return data, path, hit


def _slice_ctx(s: dict, C: int) -> dict:
    s = dict(s)
    s["ctx_obs"], s["ctx_act"] = s["ctx_obs"][:, -C:], s["ctx_act"][:, -C:]
    return s


def val_loss(model, val_batches, amp, seed=0):
    """Mean model.loss over fixed validation windows with a fixed RNG seed (models whose loss needs autograd, e.g.
    score matching w.r.t. inputs, set `loss_needs_grad = True`)."""
    model.eval()
    tot, n = 0.0, 0
    grad = torch.enable_grad() if getattr(model, "loss_needs_grad", False) else torch.no_grad()
    with torch.random.fork_rng(devices=[] if not torch.cuda.is_available() else None), grad:
        torch.manual_seed(seed)
        for b in val_batches:
            with amp():
                l, _ = model.loss(b)
            k = b["next_obs"].shape[0]
            tot += float(l.detach()) * k
            n += k
    model.train()
    return tot / max(n, 1)


def run(args, build_fn=None) -> dict:
    t0 = time.time()
    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(args.device)
    use_amp = dev.type == "cuda" if args.amp == "auto" else args.amp == "on"
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    from contextlib import nullcontext

    def amp():
        return torch.autocast(dev.type, dtype=torch.bfloat16) if use_amp else nullcontext()

    torch.manual_seed(args.seed)
    dials = parse_dials(args.dials)
    env = make_env(args.domain, device=dev, **dials)
    if args.data_only:
        _, cpath, hit = load_data(args, env, dials, dev)
        return {"cache": str(cpath), "cache_hit": hit, "wall_s": time.time() - t0}

    # ------------------------------------------------------------- data
    _sync(dev)
    td = time.time()
    data, cpath, hit = load_data(args, env, dials, dev)
    _sync(dev)
    t_data = time.time() - td
    stats = data["stats"]
    C = args.ctx
    obs_dim, act_dim = data["train"]["obs"].shape[-1], data["train"]["act"].shape[-1]
    tr_n = normalise(data["train"]["obs"], stats)
    va_n = normalise(data["val"]["obs"], stats)
    te_n = normalise(data["test"]["obs"], stats)

    # ------------------------------------------------------------ model
    kw = json.loads(args.model_kw)
    if build_fn is None:
        from .models import build as build_fn
    layout = None if args.flat else layout_from_env(env)
    model = build_fn(args.family, obs_dim, act_dim, C, args.size, layout=layout, **kw).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    from .models.base import SIZES
    model_info = {"family": args.family, "size": args.size, "preset": SIZES.get(args.size), "layout": layout,
                  "n_params": n_params}
    print(json.dumps({"model": model_info}), flush=True)
    if "static" in env.groups:
        if hasattr(model, "set_static_mask"):
            model.set_static_mask(env.groups["static"].to(dev))
        else:
            print("warning: model has no set_static_mask; static features are not held fixed in rollouts")
    if hasattr(model, "fit_stats"):
        model.fit_stats(normalised_deltas(tr_n, seed=args.seed).to(dev))
    K = max(args.fut_k, int(getattr(model, "fut_k", 0) or 0))

    trw = Windows(tr_n, data["train"]["act"], dev)
    vaw = Windows(va_n, data["val"]["act"], dev)
    tew = Windows(te_n, data["test"]["act"], dev)
    vg = vaw.grid(args.val_windows, C, K, seed=args.seed + 5)
    vb = 512
    val_batches = [{k: v[i:i + vb] for k, v in vg.items()} for i in range(0, args.val_windows, vb)]

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd, fused=dev.type == "cuda")
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(args.steps, args.warmup, args.min_lr_frac))
    gen = torch.Generator(device="cpu").manual_seed(args.seed + 17)
    sel_pts = sorted({max(1, round(args.steps * (i + 1) / args.n_select)) for i in range(max(1, args.n_select))})
    log_every = max(1, args.steps // 20)
    curve, vals, best = [], [], (float("inf"), 0, None)
    run_loss, run_n, nonfinite = 0.0, 0, 0

    _sync(dev)
    tt = time.time()
    model.train()
    for step in range(1, args.steps + 1):
        b = trw.sample(args.batch, C, K, generator=gen)
        with amp():
            loss, logs = model.loss(b)
        if not torch.isfinite(loss):
            nonfinite += 1
            opt.zero_grad(set_to_none=True)
            if nonfinite > 50:
                raise RuntimeError("too many non-finite losses")
            sched.step()
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        opt.step()
        sched.step()
        if hasattr(model, "after_step"):
            model.after_step()
        run_loss += float(loss.detach()) if step % 10 == 0 or step == args.steps else 0.0
        run_n += 1 if step % 10 == 0 or step == args.steps else 0
        if step % log_every == 0 or step == args.steps:
            curve.append({"step": step, "loss": run_loss / max(run_n, 1),
                          **{k: float(v) for k, v in (logs or {}).items()}})
            run_loss, run_n = 0.0, 0
        if step in sel_pts:
            v = val_loss(model, val_batches, amp, args.seed)
            vals.append({"step": step, "val_loss": v})
            if v < best[0] or best[2] is None:
                best = (v, step, {k: t.detach().clone() for k, t in model.state_dict().items()})
    if best[2] is not None:
        model.load_state_dict(best[2])
    _sync(dev)
    t_train = time.time() - tt

    # ------------------------------------------------------------- eval
    te = time.time()
    test_win = tew.grid(args.test_windows, C, 0, seed=args.seed + 7)
    ade_win = tew.grid(args.test_windows, C, args.ade_k, seed=args.seed + 8)
    bset, rset = _slice_ctx(data["bset"], C), _slice_ctx(data["rset"], C)
    metrics = evaluate(model, env, stats, test_win, ade_win, rset, bset, args.samples, args.seed, args.eval_chunk)
    _sync(dev)
    t_eval = time.time() - te

    std = stats["obs_std"]
    groups = {k: v.cpu() for k, v in env.groups.items()}
    dataset = {
        "obs_dim": obs_dim, "act_dim": act_dim, "groups": {k: int(v.sum()) for k, v in groups.items()},
        "train_transitions": int(data["train"]["act"].shape[0] * data["train"]["act"].shape[1]),
        "cache": str(cpath) if cpath else None, "cache_hit": bool(hit),
        "effect_shares": effect_shares(bset["T"], bset["D"], bset["R"], groups, scale=std),
        "effect_shares_h": {
            g: {"rms_T": (bset["T"][..., m] / std[m]).pow(2).mean((0, 1, 3)).sqrt().tolist(),
                "rms_R": (bset["R"][..., m] / std[m]).pow(2).mean((0, 1, 3)).sqrt().tolist()}
            for g, m in groups.items() if g != "static"},
        "delta_std_over_obs_std": (stats["delta_std"] / std).mean().item(),
        "obj_spread": (bset["obj"].max(-1).values - bset["obj"].min(-1).values).mean().item(),
    }
    wall = time.time() - t0
    gpu_s = (t_train + t_eval + (t_data if not hit else 0.0)) if dev.type == "cuda" else 0.0
    out = {
        "config": {**vars(args), "dials": dials, "device_used": str(dev), "amp_used": use_amp, "fut_k_used": K},
        "dataset": dataset,
        "train": {"curve": curve, "val": vals, "selected_step": best[1], "selected_val_loss": best[0],
                  "nonfinite_steps": nonfinite},
        "metrics": metrics,
        "n_params": n_params,
        "model": model_info,
        "timing": {"wall_s": wall, "data_s": t_data, "train_s": t_train, "eval_s": t_eval,
                   "gpu_seconds_est": gpu_s, "steps_per_s": args.steps / max(t_train, 1e-9),
                   "max_mem_gb": torch.cuda.max_memory_allocated(dev) / 1e9 if dev.type == "cuda" else 0.0,
                   "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None},
    }
    return out


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None if math.isnan(x) else (1e308 if x > 0 else -1e308)
    return x


def write_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(_clean(obj), indent=1))
    tmp.replace(path)


def main(argv=None, build_fn=None):
    args = get_args(argv)
    if args.data_only:
        out = run(args, build_fn)
        print(json.dumps(out))
        return out
    if not args.out:
        raise SystemExit("--out is required")
    out = run(args, build_fn)
    write_json(out, args.out)
    m = out["metrics"]
    print(json.dumps({k: m.get(k) for k in ("fact_nmse", "ade_8", "dist_w1", "react_nmse", "alpha", "beta",
                                             "react_nmse_bc", "rank_spearman", "regret")}
                     | {"others_h": m.get("total_nmse_h", {}).get("others", [])[:6],
                        "others_h_bc": m.get("total_nmse_h_bc", {}).get("others", [])[:6]}
                     | {"wall_s": round(out["timing"]["wall_s"], 1)}))
    return out


if __name__ == "__main__":
    main()
