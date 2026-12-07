# Pre-registration: reaction fidelity of learned world models

Written 2026-11-20, before any model has been trained or any result seen. Changes after this date are logged at the
bottom with the reason; the original text stays.

## Hypotheses
- **H1 (headline: realism does not predict reactivity).** Across trained models within a domain, the ranking by
  realism metrics (fact_nmse, ade_8, dist_w1; and their mean rank) is weakly related to the ranking by reaction fidelity
  (react_nmse on the others group). Test: Kendall tau between each realism metric and react_nmse, per domain, over all
  main-grid models (families x sizes x reactivity levels x seeds; ranks computed within each reactivity level and pooled).
  Supported if tau < 0.5 in at least two of three domains for the mean-rank realism score.
  **Stop rule:** if tau > 0.7 in all three domains, H1 is rejected and the headline is dropped (the paper becomes the
  decomposition result only).
- **H2 (direct before reaction).** Models capture the direct part better than the reaction part: on the others group,
  capture coefficient alpha > beta, and total_nmse restricted to steps/features dominated by R exceeds that dominated by
  D. Test: paired comparison over models (sign test), per domain.
- **H3 (memory).** react_nmse decreases with context length C (1 -> 4 -> 16), and the decrease is larger at larger
  react_delay. Test: mixed model react_nmse ~ C * delay + (1 | family) + (1 | seed) on the mechanism grid.
- **H4 (objective).** Among latent-prediction models, the inverse-dynamics objective (jepa_idm) has lower beta
  (captures less reaction) than jepa at equal factual error; generative families (ar, diff, ebm) differ from
  deterministic det in beta. Two-sided; reported with CIs, no directional claim beyond jepa_idm < jepa.
- **H5 (effect size).** beta falls as ego_strength falls (the effect becomes small relative to exogenous variation),
  with a family-dependent threshold. Reported descriptively with the threshold estimate per family.

## Design
- Domains: arena, market, traffic (all simulated). Training data: ego actions from the design law (randomised).
- Main grid: 7 families (det, ar, diff, rssm, jepa, jepa_idm, ebm) x 3 sizes (s, m, l) x 3 reactivity levels
  (0.5, 1, 2 relative to default; exact values fixed per domain after calibration, before training) x 3 seeds, C = 4,
  react_delay = default. Seeds may be increased to 5 if budget allows; decided before looking at results.
- Mechanism grid: families {det, jepa, rssm, ar} x C {1, 4, 16} x react_delay {0, 2, 4} x 3 seeds, size m.
- Effect-size grid: 7 families x ego_strength {0.1, 0.25, 0.5, 1, 2} x 3 seeds, size m, C = 4.
- Equal training budget per size (steps x batch), hyper-parameters tuned per family on arena at reactivity 1, size m,
  seed 100 (a seed not used in the grids) on validation one-step loss only — never on effect metrics.
- Model selection inside a run: validation one-step loss only.
- Test sets: disjoint world seeds; branch sets with n_cand candidates, plan length P, horizon H fixed per domain at
  calibration time and recorded here before training.

## Exclusions
A run is excluded only if training diverges (NaN) — reported with counts. No other exclusions.

## Pilot
A pilot on arena (4 families, 1 size, 3 seeds) is used to debug the pipeline and set the per-family hyper-parameters.
Pilot effect metrics are reported but excluded from the hypothesis tests.

## Change log
- 2026-11-20 (before any main-grid training; pilot running, no effect metrics seen yet):
  - Mediator convention fixed: D holds ALL of the others' decisions at null-branch values (pure mechanics); R is
    everything mediated by others' decisions. R is therefore nonzero at reactivity 0 in arena and market (actors
    respond to states our action moved mechanically); in traffic R = 0 at reactivity 0 by construction.
  - Reactivity levels for the main grid: {0.25, 0.5, 1.0} in every domain (not 0.5/1/2): in traffic, reactivity
    blends ego-absent and ego-present decisions, and values > 1 would extrapolate that blend. Default react_delay = 2.
  - Branch-set settings for every domain: n_cand 8, plan length P 4, horizon H 16, 256 evaluation states, 8 samples
    for stochastic families; realism rollouts H 32.
- 2026-11-20, after pilot v1 (flat time-token backbone) and pilot v2 (entity backbone), before any main-grid run.
  Pilot effect metrics WERE seen (allowed by "Pilot"); the changes below are disclosed for that reason.
  - Backbone changed to per-entity tokens with attention across entities (pilot v1: no family learned any effect
    on other actors in arena/traffic, NMSE ≈ 1.0). JEPA uses a stop-gradient target (it collapsed without one).
  - Arena base dials: ego_strength 3, noise_scale 0.1 (pilot v2: at default dials effects on others were learnable but
    weaker; the strong setting gives a wider spread of model quality). Effect-size grid multiplies this base.
  - Tuning protocol (seed 100, arena base dials, reactivity 1, size m; criterion = fact_nmse, the validation one-step
    error; never an effect metric): lr in {1e-4, 3e-4, 1e-3} for det, ar, diff, jepa, jepa_idm; for ebm the Langevin
    sampler (steps, levels, step scale, sigma_max); for rssm latent size, free bits, KL weight and lr. The chosen
    setting per family is used unchanged in all domains and grids.
  - Training budget for all grids: 20k steps x batch 256 (pilot: curves flatten by then for det/ar/jepa).
  - Analysis operationalisation (rfid/analyze.py, fixed before main-grid results): H1 uses Kendall tau-b, bootstrap
    within reactivity level; H2 secondary test: a horizon step is "reaction-dominated" if rms_R_h^2 / rms_T_h^2 > 0.5,
    one-sided sign test that total_nmse_h_bc on others is higher on reaction-dominated steps; H3 uses OLS with family
    and seed fixed effects (statsmodels unavailable) with HC1 and bootstrap CIs; H4 regresses the paired beta
    difference on the paired fact_nmse difference (intercept = gap at equal factual error); H5 reports the strength
    multiplier where mean beta first reaches half its maximum (log interpolation). All effect metrics use the
    sampling-bias-corrected (_bc) versions.
  - Tuning outcome (fact_nmse on the tuning seed): lr 1e-3 for det (0.310 vs 0.316 at 3e-4), ar (0.337 vs 0.340),
    diff (0.372 vs 0.393); lr 3e-4 for jepa (0.340) and jepa_idm (0.343). rssm: zdim 64, kl_weight 0.1, lr 3e-4
    (0.634; other settings 0.651-0.663). ebm: Langevin 100 steps over 20 levels (0.539); 200 steps / 40 levels gave
    0.535 at twice the evaluation cost and was not chosen (difference within seed noise). rssm and ebm remain far
    behind the other families on one-step error after tuning (~0.54-0.63 vs 0.31-0.37).
- 2026-11-20, main grid running, first run diverged (arena diff size l, lr 1e-3, non-finite losses) before any
  grid metrics were read: divergence fallback added. A run that diverges is rerun once with lr divided by ~3
  (1e-3 -> 3e-4, 3e-4 -> 1e-4), same seed; the rerun replaces the missing output and is flagged `lr_fallback` in the
  analysis table. The count of diverged runs per family/size is reported. Runs that diverge again are excluded.
- 2026-11-21, main grid ~75% complete; failure handling, decided from run logs only (no metrics read):
  37 runs had failed. 28 diverged (ar m/l 23, ebm l 2, det l 2, diff l 1) and are rerun under the divergence fallback
  (`scripts/rfid_rerun_jobs.py --kind div`). 9 rssm runs (sizes m/l) hit CUDA out-of-memory during evaluation
  rollouts while packed with other jobs on the same GPU. That is an infrastructure failure, not a training outcome,
  so they are rerun with unchanged settings at one job per GPU slot group (`--kind oom`) and are not flagged. The
  analysis flags fallback reruns as `lr_fallback` (lr below the family's tuned lr) and reports their counts.
- 2026-11-23, after all results were seen and in response to review (NOT pre-registered): the main grid was trained
  on three further seeds (3, 4, 5; 567 runs) with the registered settings, tuned learning rates and the same
  failure rules. They are stored separately (`results/rfid/grid_s345/`) and used only for the seed-level replication
  and uncertainty analysis (`rfid/explore.py`, E10: tau within each seed, t-interval over seeds, seed-cluster
  bootstrap, tau on the new seeds alone). The pre-registered H1-H5 tests stay on seeds 0-2 as registered. Failures under the
  same rules: 28 diverged runs were rerun once at the fallback lr and 7 rssm out-of-memory runs were rerun unchanged;
  all reruns finished, none excluded. The jobs ran on two 4-GPU pods (queue logs `results/rfid/logs/seeds345_*`). Also
  corrected: the compute figure previously reported as GPU-hours was the sum of per-run wall time; GPU-hours are now
  taken from device occupancy in the queue logs (E7).
