# Realistic but Not Reactive?

Code, pre-registration and run results for the paper *Realistic but Not Reactive? Decomposing How Learned World
Models Predict the Effects of an Agent's Actions on Other Actors* (John Donaghy, Gensyn, 2026).

The paper asks whether the realism metrics used to choose learned world models tell us how well a model predicts
the effect of our action on other actors. In three simulators with replayable randomness, each test state is rolled
out three times with the same noise:

- **factual** `F(a)`: the ego plays plan `a`, and the other actors decide as usual;
- **null** `N`: the ego plays the null plan, and we record the other actors' decisions;
- **frozen** `Z(a)`: the ego plays `a`, but the other actors' decisions are fixed at their null-branch values.

The total effect is `T = F(a) - N`, the direct effect is `D = Z(a) - N` and the reaction is `R = T - D`. A world
model's predicted effect (its rollout under `a` minus its rollout under the null plan) is scored against these.

## Layout

| Path | Contents |
|---|---|
| `rfid/core.py`, `rfid/branches.py` | observation layout, environment protocol, the three-branch ground truth |
| `rfid/envs/` | the three vectorised simulators: `arena.py` (wraps `mactor/env.py`), `market.py` (limit-order book), `traffic.py` (multi-lane traffic) |
| `rfid/models/` | the seven model families: `det`, `ar`, `diff`, `rssm`, `jepa` and `jepa_idm` (`jepa.py`), `ebm` |
| `rfid/data.py`, `rfid/run.py`, `rfid/eval.py` | data collection, one training run, realism and effect metrics |
| `rfid/analyze.py` | pre-registered tests (H1-H5) |
| `rfid/explore.py`, `rfid/random_baseline.py` | exploratory analyses and the random-plan baseline |
| `rfid/paper_figs.py` | the paper's figures, tables and number macros |
| `scripts/` | job lists for the grids, a GPU job packer, the divergence/OOM rerun pass |
| `tests/` | CPU tests for the simulators, models, harness and analysis |
| `DESIGN.md`, `PREREG.md` | design specification and pre-registration (with its dated change log) |
| `results/rfid/grid/` | 1107 run JSONs: main, mechanism and effect-size grids, seeds 0-2 |
| `results/rfid/grid_s345/` | 567 run JSONs: replication on seeds 3-5 |
| `results/rfid/analysis/`, `results/rfid/explore/` | outputs of the analysis scripts (`summary.md` reports H1-H5) |
| `results/rfid/logs/` | GPU queue logs, used only to compute the reported GPU-hours |

## Setup

```
python -m venv .venv && . .venv/bin/activate
pip install -e '.[test]'
python -m pytest tests                    # CPU; a few slow model tests run only with RFID_SLOW=1
```

## Reproducing the paper

Regenerate the analyses and the paper's figures, tables and numbers from the included runs (CPU, a few minutes):

```
python -m rfid.analyze --runs results/rfid/grid --out results/rfid/analysis
python -m rfid.explore --runs results/rfid/grid --out results/rfid/explore
python -m rfid.random_baseline --runs results/rfid/grid --out results/rfid/analysis/random_regret.json
python -m rfid.paper_figs --runs results/rfid/grid --analysis results/rfid/analysis --explore results/rfid/explore \
    --out paper_out
```

Train a single model (one domain, dial setting, family, size, context length and seed):

```
python -m rfid.run --domain arena --dials reactivity=1,react_delay=2 --family det --size m --ctx 4 --seed 0 \
    --steps 20000 --batch 256 --out results/rfid/runs/example.json
```

Re-run a full grid on GPUs (the paper's grids took about 37 GPU-hours, plus 22 for seeds 3-5):

```
python scripts/rfid_grid_jobs.py --grid all --seeds 0,1,2 > jobs.txt
python scripts/rfid_queue.py --jobs jobs.txt --gpus 4 --per-gpu 5 --log-dir results/rfid/logs/grid
```

## Citation

```
@misc{donaghy2026realistic,
  title  = {Realistic but Not Reactive? Decomposing How Learned World Models Predict the Effects of an Agent's
            Actions on Other Actors},
  author = {Donaghy, John},
  year   = {2026},
  note   = {Gensyn}
}
```

## Licence

MIT; see `LICENSE`.
