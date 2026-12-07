"""Figures, tables and number macros for the paper (rfid-report/). Reads the grid runs and the analysis JSONs.

python -m rfid.paper_figs --runs results/rfid/grid --analysis results/rfid/analysis --explore results/rfid/explore \
    --out rfid-report
"""
import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .analyze import DOMAINS, FAMILIES, load_runs  # noqa: E402

COL = dict(zip(FAMILIES, ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#eda100", "#e87ba4", "#008300"]))
MRK = dict(zip(FAMILIES, ["o", "s", "^", "v", "D", "P", "X"]))
NAME = {"det": "Det", "ar": "AR", "diff": "Diffusion", "rssm": "RSSM", "jepa": "JEPA", "jepa_idm": "JEPA+IDM",
        "ebm": "EBM"}
DNAME = {"arena": "Arena", "market": "Market", "traffic": "Traffic"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 8,
    "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42})


def decomp(m: pd.DataFrame) -> pd.DataFrame:
    """Split total-effect NMSE on others into in-span error along D and R (from alpha, beta and the true energy shares;
    column "under") and the residual orthogonal to span(D, R) (column "spurious", reported as "residual" in the paper:
    it need not be a made-up effect). Least-squares residual is orthogonal to D and R, so
    NMSE = (a-1)^2 sD + (b-1)^2 sR + (a-1)(b-1)(1 - sD - sR) + eps (shares of |T|^2; cross term from |T|^2 identity).
    Uses the sampling-bias-corrected NMSE, so eps excludes Monte-Carlo noise of stochastic families."""
    m = m.copy()
    sR, fr = m.others_share_R, m.others_frac_R
    sD = sR * (1 / fr - 1)
    a, b = m.alpha, m.beta
    m["under"] = (a - 1) ** 2 * sD + (b - 1) ** 2 * sR + (a - 1) * (b - 1) * (1 - sD - sR)
    m["spurious"] = m.total_nmse_bc_others - m["under"]
    m["sD"], m["cross"] = sD, 1 - sD - sR
    return m


def plain_log(ax, axis="both"):
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    for a in ([ax.xaxis, ax.yaxis] if axis == "both" else [getattr(ax, axis + "axis")]):
        if a.get_scale() == "log":
            a.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 5)))
            a.set_major_formatter(fmt)
            a.set_minor_formatter(NullFormatter())


def legend_handles():
    return [plt.Line2D([], [], ls="", marker=MRK[f], color=COL[f], mec="white", mew=0.4, ms=5, label=NAME[f])
            for f in FAMILIES]


def fig_h1(main, h1j, ex, out):
    fig, axs = plt.subplots(2, 3, figsize=(6.75, 3.9))
    for j, d in enumerate(DOMAINS):
        s = main[main.domain == d]
        for r, (y, lab) in enumerate([("react_nmse_bc", r"reaction NMSE $E_R$"),
                                      ("beta", r"reaction capture $\beta$")]):
            ax = axs[r, j]
            for f in FAMILIES:
                q = s[s.family == f]
                ax.scatter(q.fact_nmse, q[y], s=[{"s": 7, "m": 12, "l": 20}[z] for z in q["size"]], c=COL[f],
                           marker=MRK[f], edgecolors="white", linewidths=0.3, alpha=0.9, zorder=3)
            ax.set_xscale("log")
            if y == "react_nmse_bc":
                ax.set_yscale("log")
                ax.axhline(1, color=INK2, lw=0.8, ls="--", zorder=2)
                t = h1j["primary"][d]["mean_rank"]
                txt = rf"$\tau$={t['tau']:.2f} [{t['ci'][0]:.2f}, {t['ci'][1]:.2f}]"
            else:
                ax.axhline(0, color=INK2, lw=0.6, zorder=2)
                t = ex["E1_capture_tau"][d]["beta"]["mean_rank"]
                txt = rf"$\tau$={t['tau']:.2f} [{t['ci'][0]:.2f}, {t['ci'][1]:.2f}]"
            ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", ha="left", fontsize=7, color=INK,
                    bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
            plain_log(ax)
            if r == 0:
                ax.set_title(DNAME[d])
            if r == 1:
                ax.set_xlabel("one-step error (fact NMSE)")
            if j == 0:
                ax.set_ylabel(lab)
    fig.legend(handles=legend_handles(), loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.04),
               handletextpad=0.2, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=0.6, w_pad=0.8)
    fig.savefig(out / "fig_h1.pdf")
    plt.close(fig)


def fig_capture(main, out):
    fig, axs = plt.subplots(1, 3, figsize=(6.75, 1.95), sharey=True)
    g = main.groupby(["domain", "family"])[["alpha", "beta"]].agg(["mean", "sem"])
    x = np.arange(len(FAMILIES))
    for j, d in enumerate(DOMAINS):
        ax = axs[j]
        for k, (c, lab, off) in enumerate([("alpha", r"direct $\alpha$", -0.2), ("beta", r"reaction $\beta$", 0.2)]):
            mu = [g.loc[(d, f), (c, "mean")] for f in FAMILIES]
            se = [g.loc[(d, f), (c, "sem")] for f in FAMILIES]
            ax.bar(x + off, mu, width=0.38, yerr=1.96 * np.array(se), color=[COL[f] for f in FAMILIES],
                   alpha=1.0 if c == "alpha" else 0.45, edgecolor="white", linewidth=0.6,
                   error_kw=dict(lw=0.6, capsize=1.2, ecolor=INK2), label=lab, zorder=3,
                   hatch=None if c == "alpha" else "////")
        ax.set_xticks(x, [NAME[f] for f in FAMILIES], rotation=40, ha="right")
        ax.set_title(DNAME[d])
        ax.axhline(0, color=INK2, lw=0.6)
        ax.grid(axis="x", visible=False)
        if j == 0:
            ax.set_ylabel("capture coefficient")
    from matplotlib.patches import Patch
    axs[2].legend(handles=[Patch(fc="#8a8984", label=r"direct $\alpha$"),
                           Patch(fc="#8a8984", alpha=0.45, hatch="////", label=r"reaction $\beta$")],
                  frameon=False, loc="upper right")
    fig.tight_layout(w_pad=0.6)
    fig.savefig(out / "fig_capture.pdf")
    plt.close(fig)


def horizon_curves(runs_dir):
    rows = []
    for p in glob.glob(str(Path(runs_dir) / "*__m__c4__r1.0__k2__e1.0__s*.json")):
        j = json.loads(Path(p).read_text())
        d, f = Path(p).name.split("__")[:2]
        h = j["metrics"]["total_nmse_h_bc"]["others"]
        esh = j["dataset"]["effect_shares_h"]["others"]
        rT, rR = np.array(esh["rms_T"], float), np.array(esh["rms_R"], float)
        rows.append(dict(domain=d, family=f, h=np.array(h, float), share=rR ** 2 / np.maximum(rT ** 2, 1e-30)))
    return rows


def fig_horizon(runs_dir, out):
    rows = horizon_curves(runs_dir)
    fig, axs = plt.subplots(1, 3, figsize=(6.75, 2.1))
    for j, d in enumerate(DOMAINS):
        ax = axs[j]
        rd = [r for r in rows if r["domain"] == d]
        sh = np.nanmean([r["share"] for r in rd], 0)
        H = np.arange(1, len(sh) + 1)
        ax2 = ax.twinx()  # background shading only: R share of |T|^2 (no second scale shown)
        ax2.fill_between(H, 0, sh, color="#d6d5cf", alpha=0.6, lw=0, zorder=0, step="mid")
        ax2.set_ylim(0, 1.6)
        ax2.set_yticks([])
        ax2.spines["right"].set_visible(False)
        ax2.grid(False)
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        for f in FAMILIES:
            hs = np.array([r["h"] for r in rd if r["family"] == f])
            if not len(hs):
                continue
            ax.plot(H, np.nanmean(hs, 0), color=COL[f], lw=1.3, marker=MRK[f], ms=2.6, mec="white", mew=0.3,
                    label=NAME[f])
        ax.axhline(1, color=INK2, lw=0.8, ls="--")
        ax.axvline(4.5, color=INK2, lw=0.5, ls=":")
        ax.set_yscale("log")
        plain_log(ax, "y")
        ax.set_title(DNAME[d])
        ax.set_xlabel("horizon step $h$")
        if j == 0:
            ax.set_ylabel("total-effect NMSE on others")
        ax.text(4.7, ax.get_ylim()[1] / 1.08, "plan ends", fontsize=6, color=INK2, va="top")
    fig.legend(handles=legend_handles(), loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.08),
               handletextpad=0.2, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=0.8)
    fig.savefig(out / "fig_horizon.pdf")
    plt.close(fig)


def fig_decomp(main, out):
    m = decomp(main)
    g = m.groupby(["domain", "family"])[["under", "spurious", "total_nmse_bc_others"]].mean()
    fig, axs = plt.subplots(1, 3, figsize=(6.75, 1.95), sharey=False)
    x = np.arange(len(FAMILIES))
    for j, d in enumerate(DOMAINS):
        ax = axs[j]
        u = np.array([g.loc[(d, f), "under"] for f in FAMILIES])
        s = np.array([g.loc[(d, f), "spurious"] for f in FAMILIES])
        ax.bar(x, u, width=0.7, color=[COL[f] for f in FAMILIES], edgecolor="white", lw=0.8, zorder=3,
               label="in-span error")
        ax.bar(x, s, bottom=u, width=0.7, color=[COL[f] for f in FAMILIES], alpha=0.4, hatch="////",
               edgecolor="white", lw=0.8, zorder=3, label="residual error")
        ax.axhline(1, color=INK2, lw=0.8, ls="--", zorder=4)
        ax.set_xticks(x, [NAME[f] for f in FAMILIES], rotation=40, ha="right")
        ax.grid(axis="x", visible=False)
        ax.set_title(DNAME[d])
        if j == 0:
            ax.set_ylabel("total-effect NMSE on others")
    from matplotlib.patches import Patch
    axs[0].legend(handles=[Patch(fc="#8a8984", label="in-span error"),
                           Patch(fc="#8a8984", alpha=0.4, hatch="////", label="residual error")],
                  frameon=False, loc="upper left")
    fig.tight_layout(w_pad=0.6)
    fig.savefig(out / "fig_decomp.pdf")
    plt.close(fig)


def fig_mech(df, out):
    mech = df[df.in_mech]
    eff = df[df.in_eff]
    fig, axs = plt.subplots(1, 4, figsize=(6.75, 1.9))
    for j, d in enumerate(DOMAINS):
        ax = axs[j]
        for f in ["det", "ar", "jepa", "rssm"]:
            for k, ls in [(0, ":"), (2, "-"), (4, "--")]:
                q = mech[(mech.domain == d) & (mech.family == f) & (mech.delay == k)].groupby("ctx").beta.mean()
                ax.plot(q.index, q.values, color=COL[f], ls=ls, lw=1.0, marker=MRK[f], ms=2.5,
                        label=f"{NAME[f]}" if k == 2 else None)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 4, 16], ["1", "4", "16"])
        ax.set_title(f"{DNAME[d]}: context")
        ax.set_xlabel("context length $C$")
        if j == 0:
            ax.set_ylabel(r"reaction capture $\beta$")
    ax = axs[3]
    for f in FAMILIES:
        q = eff[(eff.family == f)].groupby("strength_mult").beta.mean()
        ax.plot(q.index, q.values, color=COL[f], lw=1.0, marker=MRK[f], ms=2.5)
    ax.set_xscale("log")
    ax.set_title("effect size (all domains)")
    ax.set_xlabel("ego strength multiplier")
    plain_log(ax, "x")
    h = [plt.Line2D([], [], color=COL[f], marker=MRK[f], ms=3, lw=1, label=NAME[f]) for f in FAMILIES]
    h += [plt.Line2D([], [], color=INK2, ls=ls, lw=1, label=f"delay $k$={k}") for k, ls in [(0, ":"), (2, "-"), (4, "--")]]
    fig.legend(handles=h, loc="lower center", ncol=10, frameon=False, bbox_to_anchor=(0.5, -0.07),
               handletextpad=0.3, columnspacing=0.8, fontsize=6.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=0.5)
    fig.savefig(out / "fig_mech.pdf")
    plt.close(fig)


def _num(x, nd=2):
    return f"${x:.{nd}f}$".replace("$-0.00$", "$0.00$")


def _tci(t, key="tau"):
    return rf"{_num(t[key])} {{\scriptsize[{_num(t['ci'][0])}, {_num(t['ci'][1])}]}}"


def _sci(p):
    if p >= 1e-3:
        return _num(p, 3)
    m, e = f"{p:.0e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


def results_tables(main, h1j, h2j, ex, out, rand=None):
    """Main-text result tables (main grid, seeds 0-2):
    realism.tex  family means of the realism metrics, one column block per domain;
    outcomes.tex family means of the effect and decision metrics, one row block per domain, best value in bold;
                 with `rand` (random_regret.json from rfid.random_baseline) a "random choice" row per domain: its
                 expected regret, and Spearman 0 (a uniformly random ranking has expected rank correlation 0);
    tau.tex      Kendall tau (within reactivity level) between realism mean rank and every outcome. All taus are
                 oriented so tau > 0 means more realistic models do better (capture and Spearman negated upstream);
    h2.tex       the pre-registered direct-vs-reaction tests (h2.json), plus the seed-level alpha-beta macros."""
    m = decomp(main)

    def mean(d, f, c):
        return m[(m.domain == d) & (m.family == f)][c].mean()
    rows = [" & ".join([NAME[f]] + [f"{mean(d, f, c):.2f}" for d in DOMAINS for c in ("fact_nmse", "ade_8", "dist_w1")])
            + r" \\" for f in FAMILIES]
    (out / "tables" / "realism.tex").write_text("\n".join(rows) + "\n\\bottomrule\n")

    cols = [("alpha", max), ("beta", max), ("react_nmse_bc", min), ("total_nmse_bc_others", min), ("spurious", min),
            ("regret", min), ("rank_spearman", max)]
    rows = []
    for d in DOMAINS:
        v = {c: {f: round(mean(d, f, c), 2) for f in FAMILIES} for c, _ in cols}
        best = {c: pick(v[c].values()) for c, pick in cols}
        for i, f in enumerate(FAMILIES):
            cells = [(rf"\textbf{{{v[c][f]:.2f}}}" if v[c][f] == best[c] else f"{v[c][f]:.2f}") for c, _ in cols]
            dom = rf"\multirow{{{len(FAMILIES) + bool(rand)}}}{{*}}{{{DNAME[d].lower()}}}" if i == 0 else ""
            rows.append(" & ".join([dom, NAME[f]] + cells) + r" \\")
        if rand:
            rows.append(" & ".join(["", r"\emph{random choice}"] + ["--"] * 5 + [f"{rand[d]['regret']:.2f}", "0.00"])
                        + r" \\")
        rows.append(r"\midrule" if d != DOMAINS[-1] else r"\bottomrule")
    (out / "tables" / "outcomes.tex").write_text("\n".join(rows) + "\n")

    E1 = {d: ex["E1_capture_tau"][d] for d in DOMAINS}
    lvl = {d: [v["tau_mean_rank"] for v in h1j["per_level_exploratory"][d].values()] for d in DOMAINS}
    spec = [
        (r"\multicolumn{4}{l}{\emph{Effect on other actors}}", None),
        (r"\quad reaction NMSE $E_R$ (primary)", lambda d: _tci(h1j["primary"][d]["mean_rank"])),
        (r"\qquad range over reactivity levels",
         lambda d: f"{_num(min(lvl[d]))} to {_num(max(lvl[d]))}"),
        (r"\qquad excluding retried runs", lambda d: _tci(ex["E6_sensitivity"][d]["no_lr_fallback"])),
        (r"\quad total-effect NMSE", lambda d: _tci(h1j["secondary"][d]["total_nmse_bc_others"], "tau_mean_rank")),
        (r"\quad residual error", lambda d: _tci(ex["E9_spurious_tau"][d])),
        (r"\quad direct capture $\alpha$", lambda d: _tci(E1[d]["alpha"]["mean_rank"])),
        (r"\quad reaction capture $\beta$", lambda d: _tci(E1[d]["beta"]["mean_rank"])),
        (r"\multicolumn{4}{l}{\emph{Effect on the ego}}", None),
        (r"\quad total-effect NMSE", lambda d: _tci(E1[d]["total_nmse_bc_ego"]["mean_rank"])),
        (r"\multicolumn{4}{l}{\emph{Decisions}}", None),
        (r"\quad regret", lambda d: _tci(h1j["secondary"][d]["regret"], "tau_mean_rank")),
        (r"\quad plan-ranking Spearman", lambda d: _tci(h1j["secondary"][d]["rank_spearman"], "tau_mean_rank")),
    ]
    rows = [r" & arena & market & traffic \\", r"\midrule"]  # header here: \multicolumn cannot open an \input file
    rows += [lab + r" \\" if fn is None else " & ".join([lab] + [fn(d) for d in DOMAINS]) + r" \\" for lab, fn in spec]
    (out / "tables" / "tau.tex").write_text("\n".join(rows) + "\n\\bottomrule\n")

    P = {d: h2j["per_domain"][d] for d in DOMAINS}
    ab = {d: P[d]["alpha_gt_beta"] for d in DOMAINS}
    rd = {d: P[d]["R_vs_D_dominated_steps"] for d in DOMAINS}
    rows = [
        r"models with $\alpha>\beta$ & " + " & ".join(f"{ab[d]['n_alpha_gt_beta']}/{ab[d]['n']}" for d in DOMAINS),
        r"\quad median $\alpha-\beta$ & " + " & ".join(_num(ab[d]["median_alpha_minus_beta"]) for d in DOMAINS),
        r"\quad sign test $p$ & " + " & ".join(_sci(ab[d]["p_one_sided"]) for d in DOMAINS),
        r"\quad mean $\alpha-\beta$ over seeds & " + " & ".join(
            rf"\abGap{D}{{}} {{\scriptsize\abGapci{D}{{}}}}" for D in (d.capitalize() for d in DOMAINS)),
        r"models with higher error on & & & ",
        r"\quad reaction-dominated steps & " + " & ".join(f"{rd[d]['n_Rdom_gt_Ddom']}/{rd[d]['n']}" for d in DOMAINS),
        r"\quad sign test $p$ & " + " & ".join(_sci(rd[d]["p_one_sided"]) for d in DOMAINS),
    ]
    (out / "tables" / "h2.tex").write_text(" \\\\\n".join(rows) + " \\\\\n\\bottomrule\n")


def tables_and_numbers(df, main, h1j, h2j, h3j, h4j, ex, out, main_all=None):
    m = decomp(main)
    L = []
    # family table (per domain)
    rows = []
    for d in DOMAINS:
        for i, f in enumerate(FAMILIES):
            q = m[(m.domain == d) & (m.family == f)]
            def ms(c, nd=2):
                return f"{q[c].mean():.{nd}f}"
            dom = rf"\multirow{{7}}{{*}}{{{DNAME[d]}}}" if i == 0 else ""
            rows.append(f"{dom} & {NAME[f]} & {ms('fact_nmse')} & {ms('ade_8')} & {ms('dist_w1')} & {ms('alpha')} & "
                        f"{ms('beta')} & {ms('react_nmse_bc')} & {ms('total_nmse_bc_others')} & {ms('spurious')} \\\\")
        rows.append(r"\midrule" if d != DOMAINS[-1] else r"\bottomrule")
    (out / "tables" / "families.tex").write_text("\n".join(rows) + "\n")
    # domain ground-truth table: per reactivity, R share and cross term on others
    rows = []
    for d in DOMAINS:
        for r in (0.25, 0.5, 1.0):
            q = m[(m.domain == d) & (m.reactivity == r)]
            rows.append(f"{DNAME[d] if r == 0.25 else ''} & {r:g} & {q.sD.mean():.2f} & {q.others_share_R.mean():.2f} & "
                        f"{q.cross.mean():.2f} \\\\")
    (out / "tables" / "groundtruth.tex").write_text("\n".join(rows) + "\n\\bottomrule\n")
    # number macros
    def mac(name, val):
        L.append(rf"\newcommand{{\{name}}}{{{val}}}")
    for d in DOMAINS:
        D = d.capitalize()
        t = h1j["primary"][d]["mean_rank"]
        mac(f"tauH{D}", f"{t['tau']:.2f}")
        mac(f"tauHci{D}", f"[{t['ci'][0]:.2f}, {t['ci'][1]:.2f}]")
        for y in ["alpha", "beta", "total_nmse_bc_ego"]:
            t = ex["E1_capture_tau"][d][y]["mean_rank"]
            nm = {"alpha": "Alpha", "beta": "Beta", "total_nmse_bc_ego": "Ego"}[y]
            mac(f"tau{nm}{D}", f"{t['tau']:.2f}")
        p = h2j["per_domain"][d] if "per_domain" in h2j else h2j[d]
        mac(f"hTwoK{D}", str(p["alpha_gt_beta"]["n_alpha_gt_beta"]))
    mac("nRuns", str(len(df)))
    mac("nMain", str(len(main)))
    mac("nFallback", str(int(df.lr_fallback.sum())))
    c = ex["E7_compute"]
    mac("gpuHours", f"{c['gpu_hours_occupied_grid']:.0f}")          # device occupancy from the queue logs
    mac("gpuHoursPrep", f"{c['gpu_hours_occupied_prep']:.1f}")
    mac("wallHoursGrid", f"{c['wall_hours_grid']:.1f}")
    mac("nDevices", str(c["n_devices"]))
    mac("runHours", f"{c['run_hours_wall_sum']:.0f}")              # sum of per-run wall time (runs packed per GPU)
    if "gpu_hours_occupied_s345" in c:                              # post-review seeds 3-5 (two pods)
        mac("gpuHoursSeeds", f"{c['gpu_hours_occupied_s345']:.0f}")
        mac("wallHoursSeeds", f"{c['wall_hours_s345']:.1f}")
        mac("nDevicesSeeds", str(c["n_devices_s345"]))
    fmt = lambda ci: f"[{ci[0]:.2f}, {ci[1]:.2f}]"
    for d in DOMAINS:
        D = d.capitalize()
        t = ex["E1_capture_tau"][d]["total_nmse_bc_others"]["mean_rank"]   # model-only target (no oracle D)
        mac(f"tauTot{D}", f"{t['tau']:.2f}")
        mac(f"tauTotci{D}", fmt(t["ci"]))
        e = ex["E10_seeds"][d]["react_nmse_bc"]
        mac(f"tauSeedMean{D}", f"{e['mean']:.2f}")
        mac(f"tauSeedT{D}", fmt(e["t_ci"]))
        mac(f"tauSeedClus{D}", fmt(e["seed_cluster_ci"]))
        f2 = lambda x: f"{x:.2f}".replace("-0.00", "0.00")
        mac(f"tauSeedRange{D}", f"{f2(min(e['per_seed'].values()))} to {f2(max(e['per_seed'].values()))}")
        if e.get("new_seeds"):
            mac(f"tauNew{D}", f"{e['new_seeds']['tau']:.2f}")
            mac(f"tauNewci{D}", fmt(e["new_seeds"]["ci"]))
        e = ex["E10_seeds"][d]["total_nmse_bc_others"]
        if e.get("new_seeds"):
            mac(f"tauTotNew{D}", f"{e['new_seeds']['tau']:.2f}")
        # all seeds pooled, with the seed-level (cluster) bootstrap interval and the per-seed range (Table 2)
        for pre, y in (("tauAll", "react_nmse_bc"), ("tauTotAll", "total_nmse_bc_others")):
            e = ex["E10_seeds"][d][y]
            mac(f"{pre}{D}", f"{e['pooled_all']['tau']:.2f}")
            mac(f"{pre}Clus{D}", fmt(e["seed_cluster_ci"]))
            mac(f"{pre}Range{D}", f"{f2(min(e['per_seed'].values()))}--{f2(max(e['per_seed'].values()))}")
            mac(f"{pre}Mean{D}", f"{e['mean']:.2f}")
            mac(f"{pre}T{D}", fmt(e["t_ci"]))
    # seed-level alpha - beta (exploratory): mean over the main-grid models of each seed, then a t-interval over seeds
    if main_all is not None:
        from scipy import stats
        for d in DOMAINS:
            s = main_all[main_all.domain == d]
            per = (s.alpha - s.beta).groupby(s.seed).mean().to_numpy()
            mu, n = per.mean(), len(per)
            hw = stats.t.ppf(0.975, n - 1) * per.std(ddof=1) / np.sqrt(n)
            mac(f"abGap{d.capitalize()}", f"{mu:.3f}")
            mac(f"abGapci{d.capitalize()}", f"[{mu - hw:.3f}, {mu + hw:.3f}]")
    mac("nSeedsAll", str(len(ex["E10_seeds"][DOMAINS[0]]["seeds"])))
    mac("nExtraRuns", str(ex.get("E10_seed_n_extra", 0)))
    (out / "numbers.tex").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/rfid/grid")
    ap.add_argument("--analysis", default="results/rfid/analysis")
    ap.add_argument("--explore", default="results/rfid/explore")
    ap.add_argument("--extra-runs", default="results/rfid/grid_s345",
                    help="extra main-grid seeds (outside the pre-registration); used for the seed-level alpha-beta check")
    ap.add_argument("--out", default="rfid-report")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "figs").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    df, _ = load_runs(a.runs)
    df = df[~df.diverged]
    main_ = df[df.in_main]
    A = Path(a.analysis)
    h1j, h2j, h3j, h4j = (json.loads((A / f"h{i}.json").read_text()) for i in (1, 2, 3, 4))
    ex = json.loads((Path(a.explore) / "explore.json").read_text())
    fig_h1(main_, h1j, ex, out / "figs")
    fig_capture(main_, out / "figs")
    fig_horizon(a.runs, out / "figs")
    fig_decomp(main_, out / "figs")
    fig_mech(df, out / "figs")
    main_all = None
    if Path(a.extra_runs).exists():
        extra, _ = load_runs(a.extra_runs)
        main_all = pd.concat([main_, extra[~extra.diverged & extra.in_main]], ignore_index=True)
    tables_and_numbers(df, main_, h1j, h2j, h3j, h4j, ex, out, main_all)
    rp = A / "random_regret.json"
    results_tables(main_, h1j, h2j, ex, out, json.loads(rp.read_text()) if rp.exists() else None)
    print("ok")


if __name__ == "__main__":
    main()
