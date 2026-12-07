# Reaction fidelity: pre-registered analysis

## Data
Runs loaded: 1107; diverged (excluded, PREREG): 0; reruns at reduced lr after a divergence (lr_fallback, PREREG): 47 {'arena/ar/m': 6, 'arena/ar/s': 1, 'arena/det/l': 2, 'arena/det/s': 2, 'arena/diff/l': 1, 'traffic/ar/l': 5, 'traffic/ar/m': 25, 'traffic/ar/s': 3, 'traffic/ebm/l': 2}.
- main grid: 567/567 present, 0 missing, 0 diverged
- mech grid: 324/324 present, 0 missing, 0 diverged
- eff grid: 315/315 present, 0 missing, 0 diverged

Statistics: numpy/scipy/pandas; statsmodels unavailable, so the H3 mixed model is approximated by OLS with family + seed (+ domain) fixed effects, HC1 robust and case-bootstrap CIs.

## H1: realism does not predict reaction fidelity
H1 supported if tau(mean_rank, react_nmse_bc) < 0.5 in >= 2 of 3 domains; stop rule (H1 rejected, headline dropped) if tau > 0.7 in all 3 domains.

| domain | n | tau fact_nmse | tau ade_8 | tau dist_w1 | tau mean-rank [95% CI] |
|---|---|---|---|---|---|
| arena | 189 | -0.00 | 0.03 | 0.14 | 0.07 [-0.03, 0.16] |
| market | 189 | 0.28 | 0.51 | 0.38 | 0.42 [0.34, 0.49] |
| traffic | 189 | 0.22 | 0.32 | 0.26 | 0.30 [0.19, 0.39] |

**Decision: H1 supported** (tau < 0.5 in 3 of 3 domains). Stop rule not triggered.

## H2: direct captured before reaction
Per domain, one-sided exact sign tests at 0.05: alpha > beta over main-grid runs, and total-effect NMSE on R-dominated steps > on D-dominated steps.

| domain | alpha>beta (k/n) | p | R-dom NMSE > D-dom (k/n) | p | verdict |
|---|---|---|---|---|---|
| arena | 168/189 | 0.0000 | 157/189 | 0.0000 | supported (both parts) |
| market | 185/189 | 0.0000 | 189/189 | 0.0000 | supported (both parts) |
| traffic | 128/189 | 0.0000 | 104/189 | 0.0951 | alpha > beta supported; horizon-split part not supported |

Horizon split: a step is R-dominated if rms_R_h^2 / rms_T_h^2 > 0.5 on the others group (dataset effect_shares_h; per-step D energy is not stored, so this is the proxy).

## H3: memory (context x delay)
OLS approximation of the pre-registered mixed model react_nmse_bc ~ log(C) * delay + (1|family) + (1|seed): family and seed fixed effects (and domain fixed effects when pooled). log(C) centred at C=4, delay centred at 2, so log_ctx is the context slope at the default delay. HC1 robust t-CIs and case-bootstrap CIs. H3 predicts log_ctx < 0 and log_ctx:delay < 0.

| fit | n | log_ctx [HC1 CI] | log_ctx:delay [HC1 CI] | interaction boot CI | verdict |
|---|---|---|---|---|---|
| arena | 108 | 0.057 [-0.027, 0.141] | 0.021 [-0.033, 0.076] | [-0.032, 0.074] | no clear context benefit; no clear growth with delay |
| market | 108 | 0.082 [0.021, 0.143] | 0.015 [-0.019, 0.049] | [-0.020, 0.049] | no clear context benefit; no clear growth with delay |
| traffic | 108 | -0.032 [-0.051, -0.014] | -0.008 [-0.020, 0.004] | [-0.020, 0.004] | context helps (log_ctx < 0, CI excludes 0); no clear growth with delay |
| pooled | 324 | 0.035 [-0.012, 0.083] | 0.010 [-0.021, 0.040] | [-0.021, 0.041] | no clear context benefit; no clear growth with delay |

**Decision (pooled): no clear context benefit; no clear growth with delay.**

## H4: objective
jepa_idm < jepa supported if the pooled fact-adjusted difference has a 95% CI (HC1) entirely below 0. Generative vs det: two-sided, reported with CIs (no directional claim).

| domain | pairs | mean d_beta (idm - jepa) [CI] | at equal fact_nmse [HC1 CI] |
|---|---|---|---|
| arena | 27 | 0.001 [-0.006, 0.008] | 0.001 [-0.007, 0.009] |
| market | 27 | 0.000 [-0.007, 0.007] | -0.002 [-0.010, 0.006] |
| traffic | 27 | 0.002 [-0.004, 0.009] | 0.004 [-0.004, 0.011] |
| pooled | 81 | 0.001 [-0.003, 0.005] | 0.001 [-0.003, 0.005] |

**Decision: jepa_idm < jepa not supported (CI includes 0 or positive).**

| family vs det (pooled) | pairs | mean d_beta [CI] | Wilcoxon p | reading |
|---|---|---|---|---|
| ar | 81 | -0.103 [-0.125, -0.081] | 0.0000 | differs from det (CI excludes 0) |
| diff | 81 | -0.089 [-0.114, -0.065] | 0.0000 | differs from det (CI excludes 0) |
| ebm | 81 | -0.217 [-0.246, -0.185] | 0.0000 | differs from det (CI excludes 0) |

## H5: effect size (descriptive)
Effect-size grid (size m, C 4, reactivity 1, delay 2). Per domain and family: mean beta over seeds at each ego_strength multiplier; threshold = smallest multiplier at which mean beta reaches 0.5 x its max over multipliers (log-linear interpolation between grid points). Kendall tau of beta vs multiplier over runs as a monotonicity summary. Descriptive only.

| domain | det | ar | diff | rssm | jepa | jepa_idm | ebm |
|---|---|---|---|---|---|---|---|
| arena | already >= 0.5 max at the smallest multiplier (0.1): threshold below grid | already >= 0.5 max at the smallest multiplier (0.1): threshold below grid | already >= 0.5 max at the smallest multiplier (0.1): threshold below grid | already >= 0.5 max at the smallest multiplier (0.1): threshold below grid | already >= 0.5 max at the smallest multiplier (0.1): threshold below grid | already >= 0.5 max at the smallest multiplier (0.1): threshold below grid | already >= 0.5 max at the smallest multiplier (0.1): threshold below grid |
| market | 0.51 | 0.43 | 0.48 | 0.57 | 0.50 | 0.58 | 0.39 |
| traffic | already >= 0.5 max at the smallest multiplier (0.1): threshold below grid | already >= 0.5 max at the smallest multiplier (0.1): threshold below grid | already >= 0.5 max at the smallest multiplier (0.1): threshold below grid | 1.14 | already >= 0.5 max at the smallest multiplier (0.1): threshold below grid | already >= 0.5 max at the smallest multiplier (0.1): threshold below grid | 0.90 |

Cells: ego_strength multiplier at which mean beta reaches half its maximum.

## Exploratory / secondary (not part of the pre-registered decisions)
H1 secondary: tau between realism mean rank and other targets (within-level ranks; rank_spearman negated so tau > 0 = realism predicts better decisions).

| domain | total_nmse_bc_others | regret | -rank_spearman |
|---|---|---|---|
| arena | 0.07 [-0.02, 0.17] | 0.47 [0.39, 0.52] | 0.52 [0.45, 0.57] |
| market | 0.43 [0.36, 0.51] | 0.47 [0.40, 0.54] | 0.47 [0.41, 0.54] |
| traffic | 0.33 [0.21, 0.42] | 0.61 [0.53, 0.67] | 0.58 [0.50, 0.65] |

H1 per reactivity level (tau mean-rank): arena: r0.25=0.07 (n=63), r0.5=0.07 (n=63), r1.0=0.06 (n=63); market: r0.25=0.40 (n=63), r0.5=0.43 (n=63), r1.0=0.43 (n=63); traffic: r0.25=0.27 (n=63), r0.5=0.36 (n=63), r1.0=0.25 (n=63)

Main-grid family means (all sizes, reactivities, seeds):

| domain | family | n | fact_nmse | react_nmse_bc | beta |
|---|---|---|---|---|---|
| arena | ar | 27 | 0.391 | 2.809 | 0.268 |
| arena | det | 27 | 0.338 | 3.862 | 0.359 |
| arena | diff | 27 | 0.367 | 3.779 | 0.281 |
| arena | ebm | 27 | 0.526 | 3.753 | 0.061 |
| arena | jepa | 27 | 0.395 | 7.276 | 0.247 |
| arena | jepa_idm | 27 | 0.395 | 7.590 | 0.249 |
| arena | rssm | 27 | 0.620 | 2.537 | 0.002 |
| market | ar | 27 | 0.340 | 1.369 | 0.106 |
| market | det | 27 | 0.276 | 1.483 | 0.118 |
| market | diff | 27 | 0.294 | 1.128 | 0.139 |
| market | ebm | 27 | 0.613 | 1.742 | 0.078 |
| market | jepa | 27 | 0.332 | 2.805 | 0.137 |
| market | jepa_idm | 27 | 0.331 | 2.710 | 0.137 |
| market | rssm | 27 | 0.291 | 1.149 | 0.111 |
| traffic | ar | 27 | 0.448 | 1.034 | 0.121 |
| traffic | det | 27 | 0.296 | 0.996 | 0.327 |
| traffic | diff | 27 | 0.353 | 1.010 | 0.117 |
| traffic | ebm | 27 | 0.551 | 1.156 | 0.014 |
| traffic | jepa | 27 | 0.340 | 1.319 | 0.234 |
| traffic | jepa_idm | 27 | 0.339 | 1.288 | 0.236 |
| traffic | rssm | 27 | 0.811 | 1.179 | 0.001 |

Figures: fig_h1_realism_vs_reaction.png, fig_h5_beta_vs_strength.png, fig_h3_react_vs_ctx.png
