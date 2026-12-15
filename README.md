# Rolling-horizon distributionally robust dispatching, charging and battery-swapping for underground battery-electric haul trucks

Simulation model, experiment drivers, parameter configuration and result records
for the study reported in the accompanying manuscript.

## What this repository contains

| Path | Content |
|---|---|
| `src/config.py` | configuration dataclasses, UG-1 topology, campaign loading |
| `src/milp_scheduler.py` | rolling-horizon MILP (mode assignment, SoC dynamics, bay/stall capacity, single-lane reservations, battery inventory, PWL degradation, chance-constraint tracks, certificate modes, terminal SoC, throughput-maximising objective) |
| `src/des_sim.py` | SimPy discrete-event simulation (master clock, single-lane resources, faults, charging/swapping, degradation bookkeeping) |
| `src/baselines.py` | scheduler presets B1-B7, ablations A1-A5, certificate variants |
| `src/queueing_bounds.py` | Erlang-C and finite-source M/M/K//N queueing models, lane-capacity bounds |
| `src/degradation.py` | semi-empirical capacity-fade model and piecewise-linearisation |
| `src/stats_utils.py` | Wilson intervals, paired t/Wilcoxon, Holm adjustment, McNemar, run loader |
| `src/run_experiments.py` | campaign orchestration (seeds, CRN pairing, aggregation) |
| `src/revision_experiments.py` | revision campaign (frozen results in `data/revision`) |
| `src/erx_revision.py` | ERX revision campaign (certificate variants, B7, n=100, sensitivity) |
| `src/erx_analysis.py` | recomputation of every number reported in the manuscript |
| `configs/` | campaign matrix and topology |
| `data/` | aggregated result CSVs; per-run JSON archives as `*.tar.gz` |
| `results/` | analysis tables recomputed from the run records |

## Environment

Python 3.14 with the packages in `requirements.txt` (numpy 2.3.5, scipy 1.18.1
which ships the HiGHS MILP solver through `scipy.optimize.milp`, SimPy 4.1.2).

```
python -m venv .venv
.venv/Scripts/activate        # Windows
pip install -r requirements.txt
```

## Reproduction

All random seeds follow `seed = config_id * 1000 + rep`; every scheduler of a
configuration shares the seed, giving common-random-number pairing.

```
# 1. base campaign (frozen; reproduces data/*.csv)
python src/run_experiments.py --jobs 6

# 2. revision campaign (frozen; reproduces data/revision/*.csv)
python src/revision_experiments.py --jobs 6

# 3. ERX revision campaign (certificate variants, B7, n=100, sensitivity)
python src/erx_revision.py --jobs 6

# 4. analysis: recomputes every reported number into results/tables_erx/
python src/erx_analysis.py
```

`erx_analysis.py` reads the aggregated CSVs under `data/` plus the per-run JSON
records of the base campaign. Those records are shipped compressed; extract the
three archives into `data/` before running the analysis (the archive members
already carry the `data/` layout):

```
tar xzf data/runs.tar.gz -C data
tar xzf data/revision_runs.tar.gz -C data
tar xzf data/erx_revision_runs.tar.gz -C data
```

Steps 1-3 above rewrite the per-run records and the aggregated CSVs; step 4
recomputes every table reported in the paper into `results/tables_erx/`.

The solver uses a 5 s wall-clock limit per rolling step, so a small share of
steps can flip between runs; the manuscript reports mean-level variation of
0.15 % or less and the reproducibility check in `results/tables_erx/
s9_reproducibility.csv` quantifies it.

## Data dictionary

`data/erx_revision/metrics.csv` - one row per (configuration, scheduler,
replication): shift throughput, coverage of the target, starvation rate,
effective-fleet ratio, queue waits, battery-life measures, plan-versus-execution
decomposition and the modelled moments.

`data/erx_revision/solve_times.csv` - one row per rolling step: solve time,
status, planned throughput, modelled mean/variance, the operative `sigma_ub`,
the Cantelli slack `s_c`, the certificate margin and the issuance flag.

## License

Code: MIT (see `LICENSE`). Data: CC BY 4.0.
