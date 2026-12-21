"""
SA with the ADAPTIVE stopping criterion of Section 3 (paper, Algorithm 1):
the search stops when no new best design is found during an entire reheating
cycle, i.e. during the iterations between two consecutive reheats.

Everything else is unchanged from ../bayesian_thetadelta_SA_final/sa_optimize.py
(wraparound Cox move, random-walk T0 with p0=0.99, geometric cooling
alpha=0.99, step size 0.1, reheat after K_freeze+1 consecutive rejections).

N_cap is only a safety cap. Reaching it is recorded in hit_cap.
"""
from __future__ import annotations
import numpy as np
from core import LogBayesCriterion, build_W_stack
from sa_optimize import cox_wraparound_move, random_walk_T0, STEPSIZE_DEFAULT, ALPHA_DEFAULT


def sa_adaptive(s, n, theta_r, delta_r, W=None, stepsize=STEPSIZE_DEFAULT,
                alpha=ALPHA_DEFAULT, K_freeze=1000, N_cap=3_000_000, seed=0):
    rng = np.random.default_rng(seed)
    if W is None:
        W = build_W_stack(s, theta_r, delta_r)
    X0 = rng.dirichlet(np.ones(s), size=n)
    weights = np.full(n, 1.0 / n)
    T0 = random_walk_T0(s, n, theta_r, delta_r, W, X0, rng, stepsize, alpha=alpha)

    crit = LogBayesCriterion(X0, weights, theta_r, delta_r, s, W=W)
    current_val = crit.value()
    best_X, best_val = crit.X.copy(), current_val
    total_iter, n_cycles = 0, 0
    cycle_lengths, cycle_best = [], []
    hit_cap = False

    while True:
        temp = T0
        no_accept = 0
        improved = False
        start_iter = total_iter
        while no_accept <= K_freeze:
            if total_iter >= N_cap:
                hit_cap = True
                break
            total_iter += 1
            k = int(rng.integers(0, n))
            i = int(rng.integers(0, s))
            x_new = cox_wraparound_move(crit.X[k], i, stepsize, rng)
            new_val = crit.propose(k, x_new)
            if new_val <= current_val or (np.isfinite(new_val) and
                                          rng.random() < np.exp(-(new_val - current_val) / temp)):
                crit.commit(k, x_new)
                current_val = new_val
                no_accept = 0
                if current_val < best_val:
                    best_val = current_val
                    best_X = crit.X.copy()
                    improved = True
            else:
                no_accept += 1
            temp *= alpha
        n_cycles += 1
        cycle_lengths.append(total_iter - start_iter)
        cycle_best.append(best_val)
        if hit_cap or not improved:
            break

    return dict(design=best_X, weights=weights, psi_I_log=float(best_val),
                n_iters=total_iter, n_cycles=n_cycles, n_reheats=n_cycles - 1,
                hit_cap=hit_cap, T0=float(T0), cycle_lengths=cycle_lengths,
                cycle_best=[float(v) for v in cycle_best])
