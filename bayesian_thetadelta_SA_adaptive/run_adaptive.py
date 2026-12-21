"""
Rerun of the 90 design problems of Section 4 (paper) with
  * the adaptive stopping criterion of Section 3 (sa_adaptive.py),
  * five random initial designs per design problem, each with its own seed,
  * R = 128 scrambled Halton draws from the prior, with one fixed scrambling
    seed per design problem, shared by the five starts.

The two delta-prior settings with delta0 = 0 give the same design problem
(the criterion depends on delta0 and sigma_delta only through their ratio),
so only dp = 0 (delta0 = 0, sigma_delta = 0.5) is run for delta0 = 0.

Each (problem, start) is checkpointed in results/start_s{s}_tp{tp}_dp{dp}_k{k}.json.
Rerunning the script skips finished starts.

Usage (Windows PowerShell or any shell, from this folder):
    python run_adaptive.py --workers 8          # run everything
    python run_adaptive.py --collect            # only merge results
    python run_adaptive.py --test               # quick check on one s=3 problem
"""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse, csv, itertools, json, time
from multiprocessing import Pool
import numpy as np
from scipy.stats import qmc
from scipy.special import ndtri

import core, baseline
from sa_adaptive import sa_adaptive

SPECIES = [3, 4, 6, 8, 10]
THETA_PRIORS = list(itertools.product([0.7, 1.0, 1.3], [0.15, 0.6]))      # tp 0..5
DELTA_PRIORS = list(itertools.product([0.0, 1.0], [0.5, 1.0]))          # dp 0..3
DP_RUN = [0, 2, 3]            # dp 1 is the same design problem as dp 0
N_STARTS = 5
R = 128
K_FREEZE = 1000
N_CAP = 3_000_000
RESULTS = "results"


def halton_seed(s, tp, dp):
    return 20261122 + 1000 * s + 10 * tp + dp


def start_seed(s, tp, dp, k):
    return 7_000_000 + 10_000 * s + 100 * tp + 10 * dp + k


def prior_draws(s, tp, dp):
    theta0, sig_eta = THETA_PRIORS[tp]
    delta0, sig_delta = DELTA_PRIORS[dp]
    P = core.n_pairs(s)
    Z = qmc.Halton(d=1 + P, scramble=True, seed=halton_seed(s, tp, dp)).random(R)
    Z = np.clip(Z, 1e-12, 1 - 1e-12)
    U = ndtri(Z)
    theta_r = np.exp(np.log(theta0) + sig_eta * U[:, 0])
    delta_r = delta0 + sig_delta * U[:, 1:]
    return theta_r, delta_r


def start_path(s, tp, dp, k):
    return os.path.join(RESULTS, f"start_s{s}_tp{tp}_dp{dp}_k{k}.json")


def run_start(task):
    s, tp, dp, k = task
    path = start_path(s, tp, dp, k)
    if os.path.exists(path):
        return path
    n = core.q_dim(s)
    theta_r, delta_r = prior_draws(s, tp, dp)
    W = core.build_W_stack(s, theta_r, delta_r)
    t0 = time.time()
    res = sa_adaptive(s, n, theta_r, delta_r, W=W, K_freeze=K_FREEZE, N_cap=N_CAP,
                      seed=start_seed(s, tp, dp, k))
    wall = time.time() - t0
    X_lat, w_lat = baseline.matched_run_design_q(s)
    psi_lat = core.psi_I_log(X_lat, w_lat, theta_r, delta_r, s, W=W)
    theta0, sig_eta = THETA_PRIORS[tp]
    delta0, sig_delta = DELTA_PRIORS[dp]
    out = dict(s=s, n=n, tp=tp, dp=dp, k=k, theta0=theta0, sigma_eta=sig_eta,
               delta0=delta0, sigma_delta=sig_delta, seed=start_seed(s, tp, dp, k),
               halton_seed=halton_seed(s, tp, dp), R=R, K_freeze=K_FREEZE, N_cap=N_CAP,
               psi_I_log=res["psi_I_log"], psi_I_log_lattice=float(psi_lat),
               Ieff_L_vs_B=float(np.exp(res["psi_I_log"] - psi_lat)),
               n_iters=res["n_iters"], n_cycles=res["n_cycles"], n_reheats=res["n_reheats"],
               hit_cap=res["hit_cap"], T0=res["T0"], wall_time_sec=wall,
               cycle_lengths=res["cycle_lengths"], cycle_best=res["cycle_best"],
               design=res["design"].tolist(), design_lattice=X_lat.tolist())
    os.makedirs(RESULTS, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, path)
    print(f"done s={s} tp={tp} dp={dp} k={k}  psi={res['psi_I_log']:.5f}  "
          f"Ieff={out['Ieff_L_vs_B']:.3f}  iters={res['n_iters']}  cycles={res['n_cycles']}  "
          f"{wall/60:.1f} min", flush=True)
    return path


def all_tasks():
    tasks = [(s, tp, dp, k) for s in SPECIES for tp in range(6) for dp in DP_RUN
             for k in range(N_STARTS)]
    return sorted(tasks, key=lambda t: -t[0])     # largest problems first


def collect():
    rows, missing = [], 0
    for s in SPECIES:
        for tp in range(6):
            for dp in DP_RUN:
                starts = []
                for k in range(N_STARTS):
                    p = start_path(s, tp, dp, k)
                    if os.path.exists(p):
                        with open(p) as f:
                            starts.append(json.load(f))
                    else:
                        missing += 1
                if not starts:
                    continue
                best = min(starts, key=lambda d: d["psi_I_log"])
                psis = [d["psi_I_log"] for d in starts]
                rows.append(dict(
                    s=s, n=best["n"], theta0=best["theta0"], sigma_eta=best["sigma_eta"],
                    delta0=best["delta0"],
                    sigma_delta="0.5, 1" if best["delta0"] == 0 else best["sigma_delta"],
                    n_starts=len(starts), best_k=best["k"],
                    psi_I_log_B=best["psi_I_log"], psi_I_log_L=best["psi_I_log_lattice"],
                    Ieff_L_vs_B=best["Ieff_L_vs_B"],
                    Ieff_worst_vs_best_start=float(np.exp(min(psis) - max(psis))),
                    any_hit_cap=any(d["hit_cap"] for d in starts),
                    mean_iters=float(np.mean([d["n_iters"] for d in starts])),
                    mean_cycles=float(np.mean([d["n_cycles"] for d in starts])),
                    mean_minutes=float(np.mean([d["wall_time_sec"] for d in starts]) / 60),
                    max_minutes=float(np.max([d["wall_time_sec"] for d in starts]) / 60)))
    with open("results_adaptive_90.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} design problems written to results_adaptive_90.csv, {missing} starts missing")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    if a.test:
        RESULTS = "results_test"
        run_start((3, 2, 2, 0)); run_start((3, 2, 2, 1))
    elif a.collect:
        collect()
    else:
        tasks = all_tasks()
        print(f"{len(tasks)} runs (90 design problems x {N_STARTS} starts), {a.workers} workers", flush=True)
        with Pool(a.workers) as pool:
            for _ in pool.imap_unordered(run_start, tasks):
                pass
        collect()
