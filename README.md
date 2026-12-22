# Bayesian I-optimal designs for GDI mixture models (simulated annealing)

Code for the design computations in Section 3 of *Bayesian I-optimal design of biodiversity experiments*:
Bayesian I-optimal designs for generalised Diversity-Interactions (GDI) models with priors on the
nonlinear parameters theta and delta, found by simulated annealing with adaptive reheating.

This version runs the starts on **all available CPUs** at the same time. The starts are not pinned to cores,
so the wall times written in the result files are **not** comparable between starts
(`"timing_comparable": false` in every result file) and must not be used as computing times.

## Contents

| Path | What it is |
|---|---|
| `REMAINING.md` | **step-by-step guide** to compute the starts that are not finished yet, on a cluster or server |
| `run_all_cpus.py` | runs the design problems on all CPUs of the job or computer |
| `remaining_tasks.txt` | the starts not finished yet (see `REMAINING.md`), for `--tasks-file` |
| `parallel_criterion.py` | optional: one start's R prior draws split over several processes (same results, faster per start) |
| `bayesian_thetadelta_SA_adaptive/` | criterion (`core.py`, `moments.py`), SA with adaptive reheating (`sa_adaptive.py`, `sa_optimize.py`), lattice benchmark (`baseline.py`), problem set-up and seeds (`run_adaptive.py`) |
| `simulation_code/gdi_misspec_core.py` | GDI model matrix and Dirichlet moments, used by `core.py` |
| `slurm/job_array.sh`, `k8s/job_all_cpus.yaml` | example jobs for SLURM and Kubernetes/OpenShift |

## Problems

s = 3, 4, 6, 8, 10 species; six priors on theta (theta0 = 0.7, 1.0, 1.3; sigma_eta = 0.15, 0.6) and three on
delta (dp 0: delta0 = 0; dp 2: delta0 = 1, sigma_delta = 0.5; dp 3: delta0 = 1, sigma_delta = 1);
five random starts per problem: 450 starts. The Bayesian criterion uses R = 512 scrambled Halton draws from
the prior. Seeds are fixed (`run_adaptive.start_seed`, `run_adaptive.halton_seed`), so every start is
reproducible on the same type of computer; another processor can change the last digits.

A start whose first reheating cycle ends within 2 x 1000 iterations is stuck and is rerun with seed
`start_seed + 1,000,000 * j`; the runs that were replaced are kept in `<results>_stuck/`.

## Usage

    pip install -r requirements.txt
    python run_all_cpus.py                               # all 450 starts, R = 512
    python run_all_cpus.py --species 8,10 --workers 32   # some species, fixed number of processes
    python run_all_cpus.py --tasks "8,3,0,2;10,4,3,1"    # single starts s,tp,dp,k
    python run_all_cpus.py --species 10 --draw-workers 8 # 8 CPUs work on each start

    # split the starts over N cluster jobs or computers: job K runs part K of N
    python run_all_cpus.py --tasks-file remaining_tasks.txt --part 1 --of 3 --draw-workers auto

Results: one JSON file per start in `results_R512/` (design, criterion value psi, lattice benchmark,
iterations, reheating cycles). Finished starts are skipped, so an interrupted run can be started again.
Large problems take long: about 0.5-5 hours per start for s = 8 and 2-17 hours for s = 10 on one core.

**The starts that are not finished yet:** `REMAINING.md` explains step by step how to compute them on a cluster or
server.

### Several processes per start

With `--draw-workers P` (P > 1) each start splits its R prior draws over P worker processes; every worker holds
the unmodified criterion of `core.py` for its block of draws, and the main process combines the R traces in
the original order. The search path, criterion value and design are identical to a single-process run with
the same seed. Each start uses about P CPUs; `--draw-workers auto` chooses P from the CPUs of the
job and the number of starts to do. Measured on Linux (s = 8, R = 512, 3000 iterations): 19.2 s with one
process, 8.8 s with P = 4, 8.0 s with P = 16. Useful when fewer starts are left than CPUs; with many starts,
one CPU per start gives more starts per hour.

Python 3.13, numpy 2.5.1, scipy 1.18.0.

## Author

Yinfu Liu

## License

MIT License, see `LICENSE`.
