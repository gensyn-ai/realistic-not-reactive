"""Pre-registered analysis of the reaction-fidelity grids (PREREG.md H1-H5).

  python -m rfid.analyze --runs results/rfid/grid --out results/rfid/analysis [--boot 2000] [--seeds auto]

Safe on partial grids: missing cells are listed, analyses with too few runs report "insufficient data" instead of
failing, and every decision is marked provisional while the grid is incomplete.

Statistics (statsmodels is not used): the pre-registered mixed model for H3 is approximated by OLS with family and seed
fixed effects (plus domain fixed effects when pooled), with HC1 robust and case-bootstrap CIs. Kendall tau is tau-b
(scipy). Sign tests are exact binomial tests. Bootstrap CIs are percentile intervals.

Conventions: every realism metric and react_nmse_bc are "lower is better", so a positive tau means "the more realistic
model also has the more faithful reaction". For decision-quality metrics, rank_spearman is negated so the same holds.
Exclusion (PREREG): a run is excluded only if training diverged (non-finite selected validation loss or fact_nmse).
Runs whose effect metric for a given test is NaN for another reason (e.g. zero true-R energy) are dropped from that test
only and counted.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

FAMILIES = ["det", "ar", "diff", "rssm", "jepa", "jepa_idm", "ebm"]
DOMAINS = ["arena", "market", "traffic"]
MECH_FAMILIES = ["det", "jepa", "rssm", "ar"]
MAIN_REACT = (0.25, 0.5, 1.0)
CTXS = (1, 4, 16)
DELAYS = (0, 2, 4)
STRENGTHS = (0.1, 0.25, 0.5, 1.0, 2.0)
BASE_STRENGTH = {"arena": 3.0, "market": 1.0, "traffic": 1.0}
GROUPS = ("ego", "others", "global", "all")
REALISM = ["fact_nmse", "ade_8", "dist_w1"]
ROOT = Path(__file__).resolve().parents[1]

NAME_RE = re.compile(
    r"^(?P<domain>[a-z]+)__(?P<family>[a-z_]+)__(?P<size>[sml])__c(?P<ctx>\d+)__r(?P<reactivity>[0-9.]+)"
    r"__k(?P<delay>\d+)__e(?P<strength_mult>[0-9.]+)__s(?P<seed>\d+)\.json$")
MIN_N = 6  # below this a correlation / test is reported as insufficient


# ----------------------------------------------------------------------------------------------------------- helpers
def _f(x):
    """float or nan."""
    try:
        return float(x) if x is not None else math.nan
    except (TypeError, ValueError):
        return math.nan


def _clean(o):
    """JSON-safe (NaN/inf -> None, numpy -> python)."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


def _dump(obj, path):
    Path(path).write_text(json.dumps(_clean(obj), indent=2))


def _fmt(x, nd=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:.{nd}f}"


def _ci_str(ci, nd=3):
    if ci is None or ci[0] is None or not np.all(np.isfinite(np.asarray(ci, float))):
        return "[n/a]"
    return f"[{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"


def _pct(a, q=(2.5, 97.5)):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return [float(np.percentile(a, q[0])), float(np.percentile(a, q[1]))] if a.size else [math.nan, math.nan]


# ----------------------------------------------------------------------------------------------------------- loading
def parse_name(name: str):
    m = NAME_RE.match(name)
    if not m:
        return None
    d = m.groupdict()
    return dict(domain=d["domain"], family=d["family"], size=d["size"], ctx=int(d["ctx"]),
                reactivity=float(d["reactivity"]), delay=int(d["delay"]), strength_mult=float(d["strength_mult"]),
                seed=int(d["seed"]))


def _cross_check(cfg_name: dict, j: dict) -> list[str]:
    c = j.get("config", {}) or {}
    dials = c.get("dials", {}) or {}
    bad = []
    for k, jk in (("domain", "domain"), ("family", "family"), ("size", "size"), ("ctx", "ctx"), ("seed", "seed")):
        if jk in c and str(c[jk]) != str(cfg_name[k]):
            bad.append(f"{k}: name={cfg_name[k]} json={c[jk]}")
    if "reactivity" in dials and not math.isclose(_f(dials["reactivity"]), cfg_name["reactivity"], abs_tol=1e-6):
        bad.append(f"reactivity: name={cfg_name['reactivity']} json={dials['reactivity']}")
    if "react_delay" in dials and int(dials["react_delay"]) != cfg_name["delay"]:
        bad.append(f"delay: name={cfg_name['delay']} json={dials['react_delay']}")
    base = BASE_STRENGTH.get(cfg_name["domain"])
    if base is not None and "ego_strength" in dials:
        exp = round(base * cfg_name["strength_mult"], 4)
        if not math.isclose(_f(dials["ego_strength"]), exp, rel_tol=1e-4, abs_tol=1e-6):
            bad.append(f"ego_strength: expected {exp} json={dials['ego_strength']}")
    return bad


def _h_list(x):
    return np.array([_f(v) for v in (x or [])], float)


def row_from_json(cfg: dict, j: dict) -> dict:
    m = j.get("metrics", {}) or {}
    tr = j.get("train", {}) or {}
    tm = j.get("timing", {}) or {}
    ds = j.get("dataset", {}) or {}
    r = dict(cfg)
    for k in ("fact_nmse", "ade_8", "dist_w1", "react_nmse", "react_nmse_bc", "alpha", "beta", "rank_spearman",
              "regret", "direct_nmse_proxy"):
        r[k] = _f(m.get(k))
    for g in GROUPS:
        r[f"total_nmse_{g}"] = _f((m.get("total_nmse") or {}).get(g))
        r[f"total_nmse_bc_{g}"] = _f((m.get("total_nmse_bc") or {}).get(g))
    sh = (ds.get("effect_shares") or {}).get("others") or {}
    r["others_share_R"] = _f(sh.get("share_R"))
    r["others_frac_R"] = _f(sh.get("frac_R"))
    r["train_s"] = _f(tm.get("train_s"))
    r["eval_s"] = _f(tm.get("eval_s"))
    r["wall_s"] = _f(tm.get("wall_s"))
    r["n_params"] = _f(j.get("n_params", (j.get("model") or {}).get("n_params")))
    r["lr"] = _f((j.get("config") or {}).get("lr"))
    r["selected_val_loss"] = _f(tr.get("selected_val_loss"))
    r["nonfinite_steps"] = _f(tr.get("nonfinite_steps"))
    r["diverged"] = (not np.isfinite(r["selected_val_loss"]) and "selected_val_loss" in tr) or not np.isfinite(
        r["fact_nmse"])
    # H2 horizon split (see h2() docstring)
    esh = ((ds.get("effect_shares_h") or {}).get("others")) or {}
    rT, rR = _h_list(esh.get("rms_T")), _h_list(esh.get("rms_R"))
    th = _h_list((m.get("total_nmse_h_bc") or {}).get("others"))
    r["h2_nmse_Rdom"] = r["h2_nmse_Ddom"] = math.nan
    r["h2_n_Rdom"] = r["h2_n_Ddom"] = 0
    if rT.size and rT.size == rR.size == th.size:
        with np.errstate(divide="ignore", invalid="ignore"):
            share = rR ** 2 / rT ** 2
        ok = np.isfinite(share) & np.isfinite(th)
        rdom, ddom = ok & (share > 0.5), ok & (share <= 0.5)
        r["h2_n_Rdom"], r["h2_n_Ddom"] = int(rdom.sum()), int(ddom.sum())
        if rdom.any():
            r["h2_nmse_Rdom"] = float(th[rdom].mean())
        if ddom.any():
            r["h2_nmse_Ddom"] = float(th[ddom].mean())
    return r


def grid_flags(df: pd.DataFrame) -> pd.DataFrame:
    df["in_main"] = (df.ctx == 4) & (df.delay == 2) & np.isclose(df.strength_mult, 1.0) & df.reactivity.isin(
        MAIN_REACT) & df["size"].isin(["s", "m", "l"])
    df["in_mech"] = (df["size"] == "m") & df.family.isin(MECH_FAMILIES) & np.isclose(df.reactivity, 1.0) & np.isclose(
        df.strength_mult, 1.0) & df.ctx.isin(CTXS) & df.delay.isin(DELAYS)
    df["in_eff"] = (df["size"] == "m") & (df.ctx == 4) & (df.delay == 2) & np.isclose(df.reactivity, 1.0) & \
        df.strength_mult.isin(STRENGTHS)
    return df


def _grid_lr() -> dict:
    try:
        spec = importlib.util.spec_from_file_location("rfid_grid_jobs", ROOT / "scripts" / "rfid_grid_jobs.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return dict(mod.LR)
    except Exception:
        return {}


def load_runs(runs_dir) -> tuple[pd.DataFrame, list[str]]:
    issues, rows = [], []
    for p in sorted(Path(runs_dir).glob("*.json")):
        cfg = parse_name(p.name)
        if cfg is None:
            issues.append(f"skipped (name does not match grid pattern): {p.name}")
            continue
        try:
            j = json.loads(p.read_text())
        except Exception as e:  # partially written file
            issues.append(f"unreadable JSON ({type(e).__name__}): {p.name}")
            continue
        bad = _cross_check(cfg, j)
        if bad:
            issues.append(f"config mismatch {p.name}: " + "; ".join(bad))
        r = row_from_json(cfg, j)
        r["file"] = p.name
        r["tag"] = p.stem
        r["config_mismatch"] = "; ".join(bad)
        rows.append(r)
    if not Path(runs_dir).is_dir():
        issues.append(f"runs directory does not exist: {runs_dir}")
    if rows:
        df = pd.DataFrame(rows)
    else:  # empty table with the full schema so every analysis degrades to "insufficient data"
        proto = row_from_json(dict(domain="", family="", size="", ctx=0, reactivity=0.0, delay=0, strength_mult=0.0,
                                   seed=0), {})
        df = pd.DataFrame(columns=list(proto) + ["file", "tag", "config_mismatch"])
    text = {"domain", "family", "size", "file", "tag", "config_mismatch", "diverged"}
    for c in df.columns:
        if c not in text:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    df["diverged"] = df["diverged"].astype(bool)
    # PREREG divergence fallback: a run trained below its family's tuned lr is a rerun after divergence
    base_lr = _grid_lr()
    df["lr_fallback"] = [bool(np.isfinite(lr) and f in base_lr and lr < 0.9 * base_lr[f])
                         for f, lr in zip(df.family, df.lr)] if len(df) else pd.Series(dtype=bool)
    for c in ("ctx", "delay", "seed", "h2_n_Rdom", "h2_n_Ddom"):
        if len(df):
            df[c] = df[c].astype(int)
    return grid_flags(df), issues


def expected_tags(seeds) -> dict[str, set]:
    """Tags expected per grid, from scripts/rfid_grid_jobs.py (fallback: the same definition inline)."""
    out = {}
    try:
        spec = importlib.util.spec_from_file_location("rfid_grid_jobs", ROOT / "scripts" / "rfid_grid_jobs.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for g in ("main", "mech", "eff"):
            out[g] = {t for t, _ in mod.grid(g, list(seeds))}
        return out
    except Exception:
        pass

    def tag(d, f, size, c, s, r=1.0, k=2, e=1.0):
        return f"{d}__{f}__{size}__c{c}__r{r}__k{k}__e{e}__s{s}"
    out = {"main": set(), "mech": set(), "eff": set()}
    for d in DOMAINS:
        for s in seeds:
            out["main"] |= {tag(d, f, z, 4, s, r) for f in FAMILIES for z in "sml" for r in MAIN_REACT}
            out["mech"] |= {tag(d, f, "m", c, s, k=k) for f in MECH_FAMILIES for c in CTXS for k in DELAYS}
            out["eff"] |= {tag(d, f, "m", 4, s, e=e) for f in FAMILIES for e in STRENGTHS}
    return out


def completeness(df: pd.DataFrame, seeds) -> dict:
    exp = expected_tags(seeds)
    have = set(df.tag) if len(df) else set()
    div = set(df.tag[df.diverged]) if len(df) else set()
    rep = {"seeds": list(seeds), "grids": {}}
    for g, tags in exp.items():
        missing = sorted(tags - have)
        rep["grids"][g] = {"expected": len(tags), "present": len(tags & have), "diverged": len(tags & div),
                           "missing": len(missing), "missing_tags": missing}
    rep["complete"] = all(v["missing"] == 0 for v in rep["grids"].values())
    rep["extra_runs_not_in_any_grid"] = sorted(have - set().union(*exp.values()))
    # per-cell counts (seeds per cell)
    if len(df):
        key = ["domain", "family", "size", "ctx", "reactivity", "delay", "strength_mult"]
        cnt = df.groupby(key).agg(n_runs=("seed", "size"), n_diverged=("diverged", "sum")).reset_index()
        rep["cells"] = cnt.to_dict("records")
        rep["n_runs"] = int(len(df))
        rep["n_diverged"] = int(df.diverged.sum())
        rep["diverged_tags"] = sorted(div)
        fb = df[df.lr_fallback]
        rep["n_lr_fallback"] = int(len(fb))
        rep["lr_fallback_by_family_size"] = {f"{d}/{f}/{z}": int(n) for (d, f, z), n in
                                             fb.groupby(["domain", "family", "size"]).size().items()}
        rep["lr_fallback_tags"] = sorted(fb.tag)
        nanc = {}
        for c in ["fact_nmse", "ade_8", "dist_w1", "react_nmse_bc", "alpha", "beta", "total_nmse_bc_others",
                  "rank_spearman", "regret"]:
            nanc[c] = int((~np.isfinite(df.loc[~df.diverged, c].astype(float))).sum())
        rep["nan_counts_non_diverged"] = nanc
    return rep


# ------------------------------------------------------------------------------------------------------------- stats
def within_level_ranks(x: np.ndarray, level: np.ndarray) -> np.ndarray:
    """Percentile ranks (rank/(n+1), average ties) computed separately within each level; NaN stays NaN."""
    out = np.full(len(x), np.nan)
    for lv in np.unique(level):
        idx = np.where((level == lv) & np.isfinite(x))[0]
        if idx.size:
            out[idx] = stats.rankdata(x[idx]) / (idx.size + 1)
    return out


def realism_scores(sub: pd.DataFrame) -> dict[str, np.ndarray]:
    lvl = sub.reactivity.to_numpy()
    rk = {m: within_level_ranks(sub[m].to_numpy(float), lvl) for m in REALISM}
    rk["mean_rank"] = np.mean(np.stack([rk[m] for m in REALISM]), 0)  # NaN if any metric is NaN
    return rk


def _tau(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return math.nan
    t = stats.kendalltau(a[ok], b[ok]).statistic
    return float(t) if np.isfinite(t) else math.nan


def tau_within_levels(sub: pd.DataFrame, xcol: str, ycol: str, ysign: float = 1.0) -> float:
    """Kendall tau between within-level ranks of xcol (realism metric or 'mean_rank') and of ysign*ycol, pooled."""
    lvl = sub.reactivity.to_numpy()
    if xcol == "mean_rank":
        x = realism_scores(sub)["mean_rank"]
    else:
        x = within_level_ranks(sub[xcol].to_numpy(float), lvl)
    y = within_level_ranks(ysign * sub[ycol].to_numpy(float), lvl)
    return _tau(x, y)


def boot_tau(sub, xcol, ycol, ysign, B, rng):
    """Resample models (runs) with replacement within each reactivity level, recompute ranks and tau."""
    groups = [np.where(sub.reactivity.to_numpy() == lv)[0] for lv in np.unique(sub.reactivity)]
    vals = np.empty(B)
    for b in range(B):
        idx = np.concatenate([rng.choice(g, g.size, replace=True) for g in groups])
        vals[b] = tau_within_levels(sub.iloc[idx], xcol, ycol, ysign)
    return _pct(vals)


def ols(y, X, names, B=0, rng=None, cluster=None):
    """OLS with HC1 robust SEs (t CIs) and optional case-bootstrap percentile CIs. Drops all-zero / collinear
    columns via lstsq (min-norm); reported coefficients are the named ones."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    n, k = X.shape
    rank = np.linalg.matrix_rank(X)
    if n <= rank + 1:
        return None
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    XtX_inv = np.linalg.pinv(X.T @ X)
    meat = (X * res[:, None] ** 2).T @ X
    V = XtX_inv @ meat @ XtX_inv * n / (n - rank)
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    tcrit = stats.t.ppf(0.975, n - rank)
    out = {"n": int(n), "df_resid": int(n - rank), "r2": float(1 - res.var() / y.var()) if y.var() > 0 else math.nan,
           "coef": {}}
    boots = None
    if B and rng is not None:
        boots = np.full((B, k), np.nan)
        for b in range(B):
            idx = rng.integers(0, n, n)
            if np.linalg.matrix_rank(X[idx]) < rank:
                continue
            boots[b] = np.linalg.lstsq(X[idx], y[idx], rcond=None)[0]
    for i, nm in enumerate(names):
        if nm.startswith("_fe_"):
            continue
        p = 2 * stats.t.sf(abs(beta[i] / se[i]), n - rank) if se[i] > 0 else math.nan
        out["coef"][nm] = {"est": float(beta[i]), "se_hc1": float(se[i]),
                           "ci_hc1": [float(beta[i] - tcrit * se[i]), float(beta[i] + tcrit * se[i])],
                           "p_hc1": float(p), "ci_boot": _pct(boots[:, i]) if boots is not None else None}
    return out


def dummies(series: pd.Series, prefix: str) -> tuple[np.ndarray, list[str]]:
    lv = sorted(series.unique(), key=str)
    cols = [(series == v).to_numpy(float) for v in lv[1:]]
    return (np.stack(cols, 1) if cols else np.zeros((len(series), 0))), [f"_fe_{prefix}={v}" for v in lv[1:]]


# ---------------------------------------------------------------------------------------------------------------- H1
def h1(df, B, rng):
    main = df[df.in_main & ~df.diverged]
    res = {"description": (
        "Kendall tau-b between realism and react_nmse_bc (others group), per domain, on main-grid runs. Each metric is "
        "converted to percentile ranks within each reactivity level, then pooled across levels. Lower is better for "
        "all metrics, so tau > 0 = realism predicts reaction fidelity. mean_rank = mean of the three realism ranks. "
        "CI: percentile bootstrap resampling runs within reactivity level (within domain)."),
        "primary": {}, "secondary": {}, "per_level_exploratory": {}}
    targets = {"secondary": [("total_nmse_bc_others", 1.0), ("regret", 1.0), ("rank_spearman", -1.0)]}
    for d in DOMAINS:
        sub = main[main.domain == d].reset_index(drop=True)
        prim = sub[np.isfinite(sub.react_nmse_bc)].reset_index(drop=True)
        res["primary"][d] = {"n_runs": int(len(prim)), "n_dropped_nan_react": int(len(sub) - len(prim)),
                             "n_per_reactivity": {str(k): int(v) for k, v in prim.reactivity.value_counts().items()}}
        for x in REALISM + ["mean_rank"]:
            if len(prim) < MIN_N:
                res["primary"][d][x] = {"tau": None, "ci": None, "note": "insufficient data"}
                continue
            res["primary"][d][x] = {"tau": tau_within_levels(prim, x, "react_nmse_bc"),
                                    "ci": boot_tau(prim, x, "react_nmse_bc", 1.0, B, rng)}
        res["secondary"][d] = {}
        for y, sgn in targets["secondary"]:
            s2 = sub[np.isfinite(sub[y])].reset_index(drop=True)
            if len(s2) < MIN_N:
                res["secondary"][d][y] = {"tau": None, "n": int(len(s2)), "note": "insufficient data"}
                continue
            res["secondary"][d][y] = {"tau_mean_rank": tau_within_levels(s2, "mean_rank", y, sgn),
                                      "ci": boot_tau(s2, "mean_rank", y, sgn, max(B // 4, 200), rng), "n": int(len(s2)),
                                      "orientation": "negated" if sgn < 0 else "as is"}
        res["per_level_exploratory"][d] = {}
        for lv in MAIN_REACT:
            s3 = prim[np.isclose(prim.reactivity, lv)].reset_index(drop=True)
            res["per_level_exploratory"][d][str(lv)] = {
                "n": int(len(s3)), "tau_mean_rank": tau_within_levels(s3, "mean_rank", "react_nmse_bc")
                if len(s3) >= 3 else None}
    taus = [res["primary"][d]["mean_rank"].get("tau") for d in DOMAINS]
    valid = [t for t in taus if t is not None and np.isfinite(t)]
    n_lt = sum(t < 0.5 for t in valid)
    supported = n_lt >= 2
    stop = len(valid) == 3 and all(t > 0.7 for t in valid)
    if len(valid) < 3 and not supported:
        verdict = f"undetermined ({len(valid)}/3 domains have enough data)"
    else:
        verdict = "supported" if supported else "not supported"
    res["decision"] = {"rule": "H1 supported if tau(mean_rank, react_nmse_bc) < 0.5 in >= 2 of 3 domains; stop rule "
                               "(H1 rejected, headline dropped) if tau > 0.7 in all 3 domains.",
                       "taus_mean_rank": dict(zip(DOMAINS, taus)), "n_domains_tau_lt_0.5": n_lt,
                       "verdict": verdict, "stop_rule_triggered": bool(stop)}
    return res


# ---------------------------------------------------------------------------------------------------------------- H2
def h2(df):
    """alpha > beta sign test; and horizon split: per run, h is R-dominated if the true reaction carries more than half
    of the true total-effect energy on the others group at that step (rms_R_h^2 / rms_T_h^2 > 0.5, from the dataset's
    effect_shares_h; D is not stored per h, so this is the operational proxy for 'R exceeds D' assuming D and R roughly
    orthogonal), else D-dominated. Statistic: mean total_nmse_h_bc[others] over R-dominated steps minus over
    D-dominated steps; one-sided sign test that it is > 0."""
    main = df[df.in_main & ~df.diverged]
    res = {"description": h2.__doc__.strip().replace("\n    ", " "), "per_domain": {}}
    for d in DOMAINS:
        sub = main[main.domain == d]
        ab = sub[np.isfinite(sub.alpha) & np.isfinite(sub.beta)]
        diff = (ab.alpha - ab.beta).to_numpy()
        k, n = int((diff > 0).sum()), int((diff != 0).sum())
        r = {"alpha_gt_beta": {"n": n, "n_alpha_gt_beta": k, "median_alpha_minus_beta": float(np.median(diff))
                               if diff.size else None,
                               "p_one_sided": float(stats.binomtest(k, n, 0.5, "greater").pvalue) if n else None}}
        hs = sub[np.isfinite(sub.h2_nmse_Rdom) & np.isfinite(sub.h2_nmse_Ddom)]
        dd = (hs.h2_nmse_Rdom - hs.h2_nmse_Ddom).to_numpy()
        k2, n2 = int((dd > 0).sum()), int((dd != 0).sum())
        r["R_vs_D_dominated_steps"] = {
            "n": n2, "n_runs_without_both_step_types": int(len(sub) - len(hs)), "n_Rdom_gt_Ddom": k2,
            "median_diff": float(np.median(dd)) if dd.size else None,
            "mean_n_Rdom_steps": float(hs.h2_n_Rdom.mean()) if len(hs) else None,
            "mean_n_Ddom_steps": float(hs.h2_n_Ddom.mean()) if len(hs) else None,
            "p_one_sided": float(stats.binomtest(k2, n2, 0.5, "greater").pvalue) if n2 else None}
        pa, pb = r["alpha_gt_beta"]["p_one_sided"], r["R_vs_D_dominated_steps"]["p_one_sided"]
        if pa is None:
            v = "insufficient data"
        elif pa < 0.05 and (pb is not None and pb < 0.05):
            v = "supported (both parts)"
        elif pa < 0.05:
            v = "alpha > beta supported; horizon-split part " + ("not testable" if pb is None else "not supported")
        else:
            v = "not supported"
        r["verdict"] = v
        res["per_domain"][d] = r
    res["decision"] = {"rule": "Per domain, one-sided exact sign tests at 0.05: alpha > beta over main-grid runs, and "
                               "total-effect NMSE on R-dominated steps > on D-dominated steps.",
                       "verdicts": {d: res["per_domain"][d]["verdict"] for d in DOMAINS}}
    return res


# ---------------------------------------------------------------------------------------------------------------- H3
def _h3_design(sub, pooled):
    lc = np.log(sub.ctx.to_numpy(float)) - math.log(4)
    dl = sub.delay.to_numpy(float) - 2
    cols, names = [np.ones(len(sub)), lc, dl, lc * dl], ["intercept", "log_ctx", "delay", "log_ctx:delay"]
    for c in (["family", "seed"] + (["domain"] if pooled else [])):
        D, nm = dummies(sub[c], c)
        cols += list(D.T)
        names += nm
    return np.stack(cols, 1), names


def h3(df, B, rng):
    mech = df[df.in_mech & ~df.diverged & np.isfinite(df.react_nmse_bc)]
    res = {"description": (
        "OLS approximation of the pre-registered mixed model react_nmse_bc ~ log(C) * delay + (1|family) + (1|seed): "
        "family and seed fixed effects (and domain fixed effects when pooled). log(C) centred at C=4, delay centred at "
        "2, so log_ctx is the context slope at the default delay. HC1 robust t-CIs and case-bootstrap CIs. H3 predicts "
        "log_ctx < 0 and log_ctx:delay < 0."), "fits": {}, "cell_means": {}}
    for d in DOMAINS + ["pooled"]:
        sub = mech if d == "pooled" else mech[mech.domain == d]
        sub = sub.reset_index(drop=True)
        if len(sub) < 12 or sub.ctx.nunique() < 2 or sub.delay.nunique() < 2:
            res["fits"][d] = {"n": int(len(sub)), "note": "insufficient data"}
            continue
        X, names = _h3_design(sub, d == "pooled")
        res["fits"][d] = ols(sub.react_nmse_bc.to_numpy(float), X, names, B=B, rng=rng) or {
            "n": int(len(sub)), "note": "insufficient data (rank)"}
        if d != "pooled":
            res["cell_means"][d] = (sub.groupby(["ctx", "delay"]).react_nmse_bc.agg(["mean", "count"]).reset_index()
                                    .to_dict("records"))

    def verdict(fit):
        if not fit or "coef" not in fit:
            return "insufficient data"
        a, b = fit["coef"]["log_ctx"], fit["coef"]["log_ctx:delay"]
        mem = a["ci_hc1"][1] < 0
        inter = b["ci_hc1"][1] < 0
        return (("context helps (log_ctx < 0, CI excludes 0)" if mem else "no clear context benefit") + "; " +
                ("benefit grows with delay (interaction < 0, CI excludes 0)" if inter else
                 "no clear growth with delay"))
    res["decision"] = {"rule": "H3 supported if log_ctx < 0 and log_ctx:delay < 0 with 95% CI excluding 0 (pooled model "
                               "with domain FE is the primary; per-domain fits reported).",
                       "verdicts": {d: verdict(res["fits"].get(d)) for d in DOMAINS + ["pooled"]}}
    return res


# ---------------------------------------------------------------------------------------------------------------- H4
PAIR_KEY = ["domain", "size", "reactivity", "seed"]


def _pairs(main, a, b):
    cols = PAIR_KEY + ["beta", "fact_nmse"]
    j = main.loc[main.family == a, cols].merge(main.loc[main.family == b, cols], on=PAIR_KEY, how="inner",
                                                suffixes=("_a", "_b")).dropna().reset_index(drop=True)
    j["d_beta"] = j.beta_a - j.beta_b
    j["d_fact"] = j.fact_nmse_a - j.fact_nmse_b
    return j


def _boot_mean(x, B, rng):
    x = np.asarray(x, float)
    if x.size < 2:
        return [math.nan, math.nan]
    return _pct(rng.choice(x, (B, x.size), replace=True).mean(1))


def _adjusted(j, B, rng, pooled):
    """d_beta = a + b * d_fact (+ domain FE in pooled, then a is the mean of domain intercepts at d_fact = 0)."""
    if len(j) < 4:
        return None
    X = [np.ones(len(j)), j.d_fact.to_numpy(float)]
    names = ["diff_at_equal_fact", "slope_d_fact"]
    if pooled and j.domain.nunique() > 1:
        # sum-to-zero domain coding so the intercept is the average over domains
        lv = sorted(j.domain.unique())
        for v in lv[:-1]:
            X.append((j.domain == v).to_numpy(float) - (j.domain == lv[-1]).to_numpy(float))
            names.append(f"_fe_domain={v}")
    return ols(j.d_beta.to_numpy(float), np.stack(X, 1), names, B=B, rng=rng)


def h4(df, B, rng):
    main = df[df.in_main & ~df.diverged]
    res = {"description": (
        "Paired by (domain, size, reactivity, seed) on the main grid. jepa_idm vs jepa: d_beta = beta(jepa_idm) - "
        "beta(jepa), adjusted for d_fact = fact_nmse difference via d_beta = a + b*d_fact (a = difference at equal "
        "factual error; pooled fit uses sum-to-zero domain effects). Directional prediction a < 0. Generative (ar, diff, "
        "ebm) vs det: two-sided paired mean difference in beta with bootstrap CI and Wilcoxon signed-rank p; "
        "fact-adjusted intercept reported as secondary."), "jepa_idm_vs_jepa": {}, "generative_vs_det": {}}
    j = _pairs(main, "jepa_idm", "jepa")
    for d in DOMAINS + ["pooled"]:
        jj = j if d == "pooled" else j[j.domain == d]
        res["jepa_idm_vs_jepa"][d] = {
            "n_pairs": int(len(jj)), "mean_d_beta": float(jj.d_beta.mean()) if len(jj) else None,
            "ci_mean_d_beta": _boot_mean(jj.d_beta, B, rng),
            "adjusted": _adjusted(jj.reset_index(drop=True), B, rng, d == "pooled")}
    for g in ("ar", "diff", "ebm"):
        jg = _pairs(main, g, "det")
        res["generative_vs_det"][g] = {}
        for d in DOMAINS + ["pooled"]:
            jj = jg if d == "pooled" else jg[jg.domain == d]
            w = None
            if len(jj) >= MIN_N and np.any(jj.d_beta != 0):
                w = float(stats.wilcoxon(jj.d_beta).pvalue)
            res["generative_vs_det"][g][d] = {
                "n_pairs": int(len(jj)), "mean_d_beta": float(jj.d_beta.mean()) if len(jj) else None,
                "ci_mean_d_beta": _boot_mean(jj.d_beta, B, rng), "wilcoxon_p_two_sided": w,
                "adjusted_secondary": _adjusted(jj.reset_index(drop=True), max(B // 4, 200), rng, d == "pooled")}
    adj = res["jepa_idm_vs_jepa"]["pooled"]["adjusted"]
    if adj and "diff_at_equal_fact" in adj["coef"]:
        c = adj["coef"]["diff_at_equal_fact"]
        v = ("supported (jepa_idm beta < jepa at equal factual error; CI excludes 0)" if c["ci_hc1"][1] < 0 else
             "not supported (CI includes 0 or positive)")
    else:
        v = "insufficient data"
    gen = {}
    for g in ("ar", "diff", "ebm"):
        ci = res["generative_vs_det"][g]["pooled"]["ci_mean_d_beta"]
        gen[g] = ("insufficient data" if not np.all(np.isfinite(ci)) else
                  ("differs from det (CI excludes 0)" if (ci[0] > 0 or ci[1] < 0) else "no clear difference"))
    res["decision"] = {"rule": "jepa_idm < jepa supported if the pooled fact-adjusted difference has a 95% CI (HC1) "
                               "entirely below 0. Generative vs det: two-sided, reported with CIs (no directional "
                               "claim).", "jepa_idm_vs_jepa": v, "generative_vs_det": gen}
    return res


# ---------------------------------------------------------------------------------------------------------------- H5
def crossing(mults, means, frac=0.5):
    """Smallest multiplier (log-linear interpolation, scanning upwards) at which mean beta reaches frac * max."""
    mults, means = np.asarray(mults, float), np.asarray(means, float)
    ok = np.isfinite(means)
    mults, means = mults[ok], means[ok]
    if means.size < 2:
        return None, "insufficient data"
    o = np.argsort(mults)
    mults, means = mults[o], means[o]
    mx = means.max()
    if not mx > 0:
        return None, "max beta <= 0 (no effect captured)"
    thr = frac * mx
    if means[0] >= thr:
        return None, f"already >= {frac} max at the smallest multiplier ({mults[0]}): threshold below grid"
    for i in range(1, len(means)):
        if means[i] >= thr:
            l0, l1 = math.log(mults[i - 1]), math.log(mults[i])
            t = (thr - means[i - 1]) / (means[i] - means[i - 1])
            return float(math.exp(l0 + t * (l1 - l0))), "interpolated"
    return None, "not reached"


def h5(df):
    eff = df[df.in_eff & ~df.diverged & np.isfinite(df.beta)]
    res = {"description": (
        "Effect-size grid (size m, C 4, reactivity 1, delay 2). Per domain and family: mean beta over seeds at each "
        "ego_strength multiplier; threshold = smallest multiplier at which mean beta reaches 0.5 x its max over "
        "multipliers (log-linear interpolation between grid points). Kendall tau of beta vs multiplier over runs as a "
        "monotonicity summary. Descriptive only."), "per_domain": {}}
    for d in DOMAINS:
        res["per_domain"][d] = {}
        for f in FAMILIES:
            s = eff[(eff.domain == d) & (eff.family == f)]
            if not len(s):
                res["per_domain"][d][f] = {"n": 0, "note": "no runs"}
                continue
            g = s.groupby("strength_mult").beta.agg(["mean", "std", "count"]).reset_index()
            thr, how = crossing(g.strength_mult, g["mean"])
            res["per_domain"][d][f] = {
                "n": int(len(s)), "by_mult": g.to_dict("records"), "threshold_mult": thr, "threshold_note": how,
                "tau_beta_vs_mult": _tau(s.strength_mult.to_numpy(float), s.beta.to_numpy(float))
                if s.strength_mult.nunique() > 1 else None}
    return res


# ----------------------------------------------------------------------------------------------------------- figures
COLORS = {"det": "#2a78d6", "ar": "#eb6834", "diff": "#1baf7a", "rssm": "#eda100", "jepa": "#e87ba4",
          "jepa_idm": "#008300", "ebm": "#6250d6"}
MARKERS = {"det": "o", "ar": "s", "diff": "^", "rssm": "D", "jepa": "v", "jepa_idm": "P", "ebm": "X"}


def figures(df, out: Path, h1r) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "font.size": 9})
    made = []
    # H1: within-level ranks, realism mean rank vs react_nmse_bc rank
    main = df[df.in_main & ~df.diverged & np.isfinite(df.react_nmse_bc)]
    if len(main):
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
        for ax, d in zip(axes, DOMAINS):
            sub = main[main.domain == d].reset_index(drop=True)
            if len(sub):
                x = realism_scores(sub)["mean_rank"]
                y = within_level_ranks(sub.react_nmse_bc.to_numpy(float), sub.reactivity.to_numpy())
                for f in FAMILIES:
                    m = (sub.family == f).to_numpy()
                    if m.any():
                        ax.scatter(x[m], y[m], s=22, c=COLORS[f], marker=MARKERS[f], label=f, edgecolors="white",
                                   linewidths=0.6)
            t = (h1r["primary"].get(d, {}).get("mean_rank") or {}).get("tau")
            ax.set_title(f"{d}  (tau = {_fmt(t, 2)}, n = {len(sub)})")
            ax.set_xlabel("realism mean rank (within reactivity; low = realistic)")
        axes[0].set_ylabel("react_nmse_bc rank (within reactivity; low = faithful)")
        axes[-1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
        fig.tight_layout()
        fig.savefig(out / "fig_h1_realism_vs_reaction.png", dpi=150)
        plt.close(fig)
        made.append("fig_h1_realism_vs_reaction.png")
    # H5: beta vs ego strength
    eff = df[df.in_eff & ~df.diverged & np.isfinite(df.beta)]
    if len(eff):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=False)
        for ax, d in zip(axes, DOMAINS):
            for f in FAMILIES:
                s = eff[(eff.domain == d) & (eff.family == f)]
                if len(s):
                    g = s.groupby("strength_mult").beta.mean()
                    ax.plot(g.index, g.values, color=COLORS[f], marker=MARKERS[f], lw=2, ms=6, label=f)
            ax.set_xscale("log")
            ax.set_title(d)
            ax.set_xlabel("ego_strength multiplier")
        axes[0].set_ylabel("beta (reaction capture), mean over seeds")
        axes[-1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
        fig.tight_layout()
        fig.savefig(out / "fig_h5_beta_vs_strength.png", dpi=150)
        plt.close(fig)
        made.append("fig_h5_beta_vs_strength.png")
    # H3: react_nmse_bc vs ctx by delay
    mech = df[df.in_mech & ~df.diverged & np.isfinite(df.react_nmse_bc)]
    if len(mech):
        shades = {0: "#86b6ef", 2: "#2a78d6", 4: "#104281"}
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
        for ax, d in zip(axes, DOMAINS):
            s = mech[mech.domain == d]
            for k in DELAYS:
                g = s[s.delay == k].groupby("ctx").react_nmse_bc.mean()
                if len(g):
                    ax.plot(g.index, g.values, color=shades[k], marker="o", lw=2, ms=6, label=f"delay {k}")
            ax.set_xscale("log", base=2)
            ax.set_xticks(list(CTXS), [str(c) for c in CTXS])
            ax.set_title(d)
            ax.set_xlabel("context length C")
        axes[0].set_ylabel("react_nmse_bc (mean over families, seeds)")
        axes[-1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
        fig.tight_layout()
        fig.savefig(out / "fig_h3_react_vs_ctx.png", dpi=150)
        plt.close(fig)
        made.append("fig_h3_react_vs_ctx.png")
    return made


# ----------------------------------------------------------------------------------------------------------- summary
def summary_md(comp, r1, r2, r3, r4, r5, df, figs) -> str:
    L = ["# Reaction fidelity: pre-registered analysis", ""]
    prov = "" if comp.get("complete") else " **(PROVISIONAL: grid incomplete)**"
    L += ["## Data", f"Runs loaded: {comp.get('n_runs', 0)}; diverged (excluded, PREREG): {comp.get('n_diverged', 0)}; "
          f"reruns at reduced lr after a divergence (lr_fallback, PREREG): {comp.get('n_lr_fallback', 0)} "
          f"{comp.get('lr_fallback_by_family_size', {})}."]
    for g, v in comp["grids"].items():
        L.append(f"- {g} grid: {v['present']}/{v['expected']} present, {v['missing']} missing, {v['diverged']} diverged")
    if comp.get("nan_counts_non_diverged"):
        nz = {k: v for k, v in comp["nan_counts_non_diverged"].items() if v}
        if nz:
            L.append(f"- NaN metrics in non-diverged runs (dropped per test only): {nz}")
    L += ["", "Statistics: numpy/scipy/pandas; statsmodels unavailable, so the H3 mixed model is approximated by OLS with "
          "family + seed (+ domain) fixed effects, HC1 robust and case-bootstrap CIs.", ""]

    L += [f"## H1: realism does not predict reaction fidelity{prov}", r1["decision"]["rule"], ""]
    L.append("| domain | n | tau fact_nmse | tau ade_8 | tau dist_w1 | tau mean-rank [95% CI] |")
    L.append("|---|---|---|---|---|---|")
    for d in DOMAINS:
        p = r1["primary"][d]
        L.append(f"| {d} | {p['n_runs']} | " + " | ".join(_fmt((p.get(m) or {}).get('tau'), 2) for m in REALISM) +
                 f" | {_fmt(p['mean_rank'].get('tau'), 2)} {_ci_str(p['mean_rank'].get('ci'), 2)} |")
    dec = r1["decision"]
    L += ["", f"**Decision: H1 {dec['verdict']}** (tau < 0.5 in {dec['n_domains_tau_lt_0.5']} of 3 domains). "
          f"Stop rule {'TRIGGERED: headline dropped' if dec['stop_rule_triggered'] else 'not triggered'}.", ""]

    L += [f"## H2: direct captured before reaction{prov}", r2["decision"]["rule"], ""]
    L.append("| domain | alpha>beta (k/n) | p | R-dom NMSE > D-dom (k/n) | p | verdict |")
    L.append("|---|---|---|---|---|---|")
    for d in DOMAINS:
        a, b = r2["per_domain"][d]["alpha_gt_beta"], r2["per_domain"][d]["R_vs_D_dominated_steps"]
        L.append(f"| {d} | {a['n_alpha_gt_beta']}/{a['n']} | {_fmt(a['p_one_sided'], 4)} | {b['n_Rdom_gt_Ddom']}/{b['n']} "
                 f"| {_fmt(b['p_one_sided'], 4)} | {r2['per_domain'][d]['verdict']} |")
    L += ["", "Horizon split: a step is R-dominated if rms_R_h^2 / rms_T_h^2 > 0.5 on the others group (dataset "
          "effect_shares_h; per-step D energy is not stored, so this is the proxy).", ""]

    L += [f"## H3: memory (context x delay){prov}", r3["description"], ""]
    L.append("| fit | n | log_ctx [HC1 CI] | log_ctx:delay [HC1 CI] | interaction boot CI | verdict |")
    L.append("|---|---|---|---|---|---|")
    for d in DOMAINS + ["pooled"]:
        f = r3["fits"].get(d) or {}
        if "coef" not in f:
            L.append(f"| {d} | {f.get('n', 0)} | n/a | n/a | n/a | insufficient data |")
            continue
        a, b = f["coef"]["log_ctx"], f["coef"]["log_ctx:delay"]
        L.append(f"| {d} | {f['n']} | {_fmt(a['est'])} {_ci_str(a['ci_hc1'])} | {_fmt(b['est'])} {_ci_str(b['ci_hc1'])}"
                 f" | {_ci_str(b['ci_boot'])} | {r3['decision']['verdicts'][d]} |")
    L += ["", f"**Decision (pooled): {r3['decision']['verdicts']['pooled']}.**", ""]

    L += [f"## H4: objective{prov}", r4["decision"]["rule"], ""]
    L.append("| domain | pairs | mean d_beta (idm - jepa) [CI] | at equal fact_nmse [HC1 CI] |")
    L.append("|---|---|---|---|")
    for d in DOMAINS + ["pooled"]:
        r = r4["jepa_idm_vs_jepa"][d]
        adj = (r["adjusted"] or {}).get("coef", {}).get("diff_at_equal_fact")
        L.append(f"| {d} | {r['n_pairs']} | {_fmt(r['mean_d_beta'])} {_ci_str(r['ci_mean_d_beta'])} | "
                 + (f"{_fmt(adj['est'])} {_ci_str(adj['ci_hc1'])}" if adj else "n/a") + " |")
    L += ["", f"**Decision: jepa_idm < jepa {r4['decision']['jepa_idm_vs_jepa']}.**", ""]
    L.append("| family vs det (pooled) | pairs | mean d_beta [CI] | Wilcoxon p | reading |")
    L.append("|---|---|---|---|---|")
    for g in ("ar", "diff", "ebm"):
        r = r4["generative_vs_det"][g]["pooled"]
        L.append(f"| {g} | {r['n_pairs']} | {_fmt(r['mean_d_beta'])} {_ci_str(r['ci_mean_d_beta'])} | "
                 f"{_fmt(r['wilcoxon_p_two_sided'], 4)} | {r4['decision']['generative_vs_det'][g]} |")
    L.append("")

    L += [f"## H5: effect size (descriptive){prov}", r5["description"], ""]
    L.append("| domain | " + " | ".join(FAMILIES) + " |")
    L.append("|---|" + "---|" * len(FAMILIES))
    for d in DOMAINS:
        cells = []
        for f in FAMILIES:
            r = r5["per_domain"][d][f]
            if r.get("n", 0) == 0:
                cells.append("no runs")
            elif r.get("threshold_mult") is not None:
                cells.append(f"{r['threshold_mult']:.2f}")
            else:
                cells.append(r.get("threshold_note", "n/a"))
        L.append(f"| {d} | " + " | ".join(cells) + " |")
    L += ["", "Cells: ego_strength multiplier at which mean beta reaches half its maximum.", ""]

    L += ["## Exploratory / secondary (not part of the pre-registered decisions)",
          "H1 secondary: tau between realism mean rank and other targets (within-level ranks; rank_spearman negated so "
          "tau > 0 = realism predicts better decisions).", ""]
    L.append("| domain | total_nmse_bc_others | regret | -rank_spearman |")
    L.append("|---|---|---|---|")
    for d in DOMAINS:
        s = r1["secondary"][d]
        L.append(f"| {d} | " + " | ".join(
            f"{_fmt(s[y].get('tau_mean_rank'), 2)} {_ci_str(s[y].get('ci'), 2)}" if s[y].get("tau_mean_rank") is not None
            else "n/a" for y in ("total_nmse_bc_others", "regret", "rank_spearman")) + " |")
    L += ["", "H1 per reactivity level (tau mean-rank): " + "; ".join(
        f"{d}: " + ", ".join(f"r{lv}={_fmt(v['tau_mean_rank'], 2)} (n={v['n']})"
                             for lv, v in r1["per_level_exploratory"][d].items()) for d in DOMAINS), ""]
    ok = df[~df.diverged] if len(df) else df
    if len(ok):
        t = ok[ok.in_main].groupby(["domain", "family"]).agg(react_nmse_bc=("react_nmse_bc", "mean"),
                                                             beta=("beta", "mean"), fact_nmse=("fact_nmse", "mean"),
                                                             n=("seed", "size")).reset_index()
        if len(t):
            L += ["Main-grid family means (all sizes, reactivities, seeds):", "",
                  "| domain | family | n | fact_nmse | react_nmse_bc | beta |", "|---|---|---|---|---|---|"]
            for _, r in t.iterrows():
                L.append(f"| {r.domain} | {r.family} | {r.n} | {_fmt(r.fact_nmse)} | {_fmt(r.react_nmse_bc)} | "
                         f"{_fmt(r.beta)} |")
            L.append("")
    if figs:
        L += ["Figures: " + ", ".join(figs), ""]
    return "\n".join(L)


# -------------------------------------------------------------------------------------------------------------- main
def run(runs_dir, out_dir, B=2000, seeds="auto", seed=0, verbose=True) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    df, issues = load_runs(runs_dir)
    found = sorted(set(int(s) for s in df.seed)) if len(df) else []
    sd = sorted(set(found) | {0, 1, 2}) if seeds == "auto" else [int(s) for s in str(seeds).split(",")]
    comp = completeness(df, sd)
    comp["load_issues"] = issues
    if verbose:
        print(f"[analyze] {len(df)} runs loaded from {runs_dir}; {int(df.diverged.sum()) if len(df) else 0} diverged")
        for i in issues:
            print("[analyze] " + i)
        for g, v in comp["grids"].items():
            print(f"[analyze] {g}: {v['present']}/{v['expected']} present, {v['missing']} missing")
            for t in v["missing_tags"][:10]:
                print(f"[analyze]   missing {t}")
            if v["missing"] > 10:
                print(f"[analyze]   ... and {v['missing'] - 10} more (see completeness.json)")
    _dump(comp, out / "completeness.json")
    df.to_csv(out / "runs.csv", index=False)
    r1, r2, r3, r4, r5 = h1(df, B, rng), h2(df), h3(df, B, rng), h4(df, B, rng), h5(df)
    for name, r in zip(("h1", "h2", "h3", "h4", "h5"), (r1, r2, r3, r4, r5)):
        r["provisional"] = not comp["complete"]
        _dump(r, out / f"{name}.json")
    figs = figures(df, out, r1)
    (out / "summary.md").write_text(summary_md(comp, r1, r2, r3, r4, r5, df, figs))
    if verbose:
        print(f"[analyze] wrote {out}/(runs.csv, completeness.json, h1-h5.json, summary.md{', ' + ', '.join(figs) if figs else ''})")
        print(f"[analyze] H1: {r1['decision']['verdict']}; stop rule {r1['decision']['stop_rule_triggered']}")
    return {"df": df, "completeness": comp, "h1": r1, "h2": r2, "h3": r3, "h4": r4, "h5": r5}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="results/rfid/grid")
    ap.add_argument("--out", default="results/rfid/analysis")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seeds", default="auto", help="seeds expected in the grid, e.g. 0,1,2 (auto: found + 0,1,2)")
    ap.add_argument("--rng-seed", type=int, default=0)
    a = ap.parse_args(argv)
    run(a.runs, a.out, B=a.boot, seeds=a.seeds, seed=a.rng_seed)


if __name__ == "__main__":
    sys.exit(main())
