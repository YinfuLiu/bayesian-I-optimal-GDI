"""
Simulated-annealing construction of a Bayesian I-optimal design -- v3, revision 2.

Reference: GDI_Bayesian_thetadelta_SA_v3.md Section 4 (revision 2, dated
2026-07-16) and the SA run specification v3 rev2. Realigned to
match Mao & Kessels (2025) / `matlab code/matlab code/Bayesian_I_optimal_SA.m`
+ `randomwalk.m` + `random_modify_element_oneattri_stepsize.m` line-by-line,
superseding the v3 (revision 1) version used for the 192-scenario grid
(`results_v3.csv`/`report_v3.md`) -- see `sa_optimize_v3rev1_backup.py` for
that version, kept for reference, not deleted. Concretely, vs. revision 1:

  REMOVED:
  - The stall counter (c_stall/K_stall/eps_stall) -- MATLAB has no such
    concept; revision 1 added it as a documented, opt-in extension beyond
    the reference, and this revision retires it per the rev2 instructions.
  - The C_max reheat-count stopping criterion -- MATLAB's outer loop only
    ever stops via `time < max_time` (translated here to `t < N_max`,
    see below); there is no cap on how many reheat cycles can occur.
  - The three-tier threshold system (Standard/Loose/Very loose) -- single
    K_freeze=1000, N_max=200,000 for this run (set at the run_grid.py call
    site, not baked in here).

  CHANGED:
  - Move proposal: reflection -> WRAPAROUND (`cox_wraparound_move`, matching
    `random_modify_element_oneattri_stepsize.m` exactly -- this is a
    reversal of v1's *deliberate* reflection choice, which was itself a
    documented deviation from this same MATLAB file; revision 2 explicitly
    asks to match the source exactly instead).
  - T0: was a fixed-formula bisection (`calibrate_T0`, retired); now a
    per-scenario random-walk estimate (`random_walk_T0`, matching
    `randomwalk.m` + the `T0 = abs(max(delta)/log(0.99))` formula used in
    every `runcocktail.m`/`runsweetener.m` call site).
  - N_max's role: no longer a "Standard tier" hard cap alongside other
    stopping criteria: it is now the ONLY stopping criterion (see below --
    `hit_N_max` is therefore always True by construction under this
    algorithm, not a diagnostic flag distinguishing two outcomes anymore).

  UNCHANGED: alpha=0.99 (fixed, not swept -- the paper found no significant
  effect), stepsize=0.1, the Metropolis accept rule, and the joint rank-2
  Woodbury update + eigenvalue-ratio singularity check in core.py (verified
  already present from the v3-revision-1 "n=q singularity bug" fix -- see
  report_v3.md Section 3 and report_v3_rev2.md's confirmation note; no
  change needed in core.py for this revision).

  N_max as a stand-in for `time < max_time` (deliberate substitution, not a
  literal match -- see report_v3_rev2.md): `Bayesian_I_optimal_SA.m`'s outer
  loop is `while time < max_time` (wall-clock, matched per-scenario to a
  competing CE algorithm's own runtime) and its inner loop is
  `while no_accept <= 1000 && time < max_time` -- both gated on wall-clock
  time, no iteration-count variable governs termination anywhere in the
  MATLAB code. This project has no competing CE run to match a wall-clock
  budget against, so `time < max_time` is replaced with `t < N_max`
  (N_max=200,000 for this run) in BOTH loop conditions, mirroring the
  MATLAB structure exactly otherwise (inner loop still exits early on
  `no_accept > K_freeze` even if `t < N_max` is still true). This is an
  iteration-count stand-in by design, not an attempt at implementing an
  actual wall-clock timer.

  Reheat trigger, exact off-by-one match (not "fixed" -- see
  SA run specification v3 rev2, point 5): implemented as
  `while no_accept <= K_freeze:` (the same `<=` form MATLAB's inner loop
  uses, not an `if no_accept >= K_freeze: reheat()` style check), so this
  exits/reheats on the (K_freeze+1)-th consecutive non-accept, exactly
  matching `Bayesian_I_optimal_SA.m`'s literal behavior (reheat fires on
  the 1001st consecutive non-accept when K_freeze=1000, not the 1000th).
  Chosen deliberately to avoid the off-by-one the run instructions flagged
  as a risk of the more "obvious"-looking `>=`-style implementation.

  Singularity sentinel (SA run specification v3 rev2, point 4):
  already satisfied by core.py's existing behavior, no change needed here.
  `LogBayesCriterion.propose()` returns a single `np.inf` for the WHOLE
  R-draw-averaged criterion the moment ANY one Halton draw's joint-update
  eigenvalue-ratio check flags a near-singular move (see
  `_woodbury_intermediates`'s `if np.any(rel < _SINGULAR_REL_EIG_TOL): return
  None` -> `propose()`'s `if inter is None: return np.inf`) -- this is
  structurally the same "poison the whole accumulator" behavior as MATLAB's
  `new_I = 100000` (not a per-draw penalty), and it flows through the
  ordinary Metropolis accept/reject step below with no separate reject
  branch, exactly as required. The literal sentinel VALUE differs (np.inf
  vs. MATLAB's finite 100000) -- a deliberate choice, not an oversight: at
  this problem's realistic T0 magnitudes (~100-300, per the random-walk
  formula below and the MATLAB reference's own sample T0 values), both
  `exp(-(100000-current)/T0)` and `exp(-(inf-current)/T0)` underflow to
  exactly 0.0 in double precision, so the two sentinels are behaviorally
  identical for this codebase's actual operating range -- see
  report_v3_rev2.md for the numeric argument in full.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

import core
from core import LogBayesCriterion, build_W_stack

# stepsize=delta=0.1 and alpha=0.99: fixed, not swept, per the rev2
# instructions ("the paper already found no significant effect and this
# project reuses its final values directly") -- unchanged from revision 1.
STEPSIZE_DEFAULT = 0.1
ALPHA_DEFAULT = 0.99


def cox_wraparound_move(P: np.ndarray, i: int, stepsize: float, rng: np.random.Generator) -> np.ndarray:
    """
    v3 spec Section 4.3 -- WRAPAROUND at the 0/1 boundary, matching
    `random_modify_element_oneattri_stepsize.m` exactly (see module
    docstring: this reverses revision 1's deliberate reflection choice).
    delta ~ Uniform(-stepsize, stepsize) via stepsize*Uniform(-1,1) (same
    distribution as the r~U(-1,1) formulation in the v3 spec/MATLAB source).
    Cox-direction rescaling of the other s-1 ingredients uses the REALIZED
    delta (recomputed post-wraparound when a wrap occurred), not the raw
    pre-wrap delta -- matching the MATLAB source's own `delta = new_value -
    X(row_idx,col_idx)` recomputation exactly.
    """
    s = P.shape[0]
    delta = stepsize * rng.uniform(-1.0, 1.0)
    raw = P[i] + delta
    if raw > 1.0:
        raw = raw - 1.0
        delta = raw - P[i]
    elif raw < 0.0:
        raw = raw + 1.0
        delta = raw - P[i]
    # else: raw already in [0,1], delta unchanged

    new_P = P.copy()
    new_P[i] = raw
    others = np.array([m for m in range(s) if m != i])
    if P[i] >= 1.0 - 1e-12:
        # degenerate: run k is (numerically) a pure vertex on ingredient i --
        # MATLAB checks exact `== 1`; a tolerance is used here for float
        # robustness (continuous Dirichlet draws essentially never land on
        # an exact 1.0, but the lattice-derived designs used elsewhere in
        # this project do contain exact vertices, so this path is real).
        new_P[others] = -delta / (s - 1)
    else:
        denom = P[others].sum()
        cox_dir = P[others] / denom
        new_P[others] = P[others] - delta * cox_dir
    return new_P


def _safe_psi(X: np.ndarray, weights: np.ndarray, theta_r: np.ndarray, delta_r: np.ndarray,
              s: int, W: np.ndarray) -> float:
    """core.psi_I_log, but treats an exactly-singular from-scratch M (a
    np.linalg.inv LinAlgError) as the same np.inf sentinel used everywhere
    else in this module, rather than crashing. Only used by
    random_walk_T0's one-off, throwaway evaluations (see there for why a
    fresh rebuild per step, not the incremental LogBayesCriterion, is used).
    """
    try:
        return core.psi_I_log(X, weights, theta_r, delta_r, s, W=W)
    except np.linalg.LinAlgError:
        return np.inf


def random_walk_T0(
    s: int, n: int, theta_r: np.ndarray, delta_r: np.ndarray, W: np.ndarray,
    X0: np.ndarray, rng: np.random.Generator, stepsize: float,
    N: int = 100, outlier_cutoff: float = 100.0, alpha: float = ALPHA_DEFAULT,
) -> float:
    """
    Per-scenario T0, matching `randomwalk.m` + the
    `T0 = abs(max(delta)/log(0.99))` formula used at every
    `runcocktail.m`/`runsweetener.m` call site: N=100 UNCONDITIONAL
    wraparound moves (no accept/reject filter -- every step is taken
    regardless of whether it improved or worsened the criterion, matching
    `randomwalk.m`'s `current_X = X_new` on every iteration) from a fresh
    copy of the scenario's initial design X0, recording |Delta Psi| at each
    step. Deltas > outlier_cutoff (matching `delta(delta<=100)`) are
    discarded as numerical outliers -- in practice this is exactly the
    mechanism that filters out the rare singular-move encounters (which
    would otherwise inject a sentinel-sized jump into the T0 estimate).
    T0 = max(remaining deltas) / |log(alpha)|.

    Does NOT mutate X0 (a fresh copy is walked) and does NOT touch the real
    search's LogBayesCriterion/incremental Minv machinery at all -- each
    step's criterion value is computed via a fresh, from-scratch
    core.psi_I_log() call (cheap: N=100 one-time evaluations, negligible
    against the real search's N_max=200,000-proposal budget, even at s=10).
    This sidesteps needing the incremental machinery to support committing
    an unconditional (possibly near-singular) move, which
    LogBayesCriterion.commit() deliberately refuses to do for the real
    search (see core.py) -- matches Bayesian_I_optimal_SA.m's own behavior
    of re-initializing `current_X = X` fresh (MATLAB passes X by value, so
    randomwalk.m's internal mutations never propagate back to the caller's
    X used to start the real search -- confirmed by reading runcocktail.m,
    which calls randomwalk(X,...) and then Bayesian_I_optimal_SA(...,X,...)
    with the SAME original X variable).
    """
    X = X0.copy()
    weights = np.full(n, 1.0 / n)
    current_val = _safe_psi(X, weights, theta_r, delta_r, s, W)

    deltas = np.empty(N)
    for t in range(N):
        k = int(rng.integers(0, n))
        i = int(rng.integers(0, s))
        x_new = cox_wraparound_move(X[k], i, stepsize, rng)
        X_trial = X.copy()
        X_trial[k] = x_new
        new_val = _safe_psi(X_trial, weights, theta_r, delta_r, s, W)
        deltas[t] = abs(new_val - current_val)
        X = X_trial          # unconditional move, matches randomwalk.m
        current_val = new_val

    ok = deltas[np.isfinite(deltas) & (deltas <= outlier_cutoff)]
    if ok.size == 0:
        return 1.0  # degenerate fallback (matches the old calibrate_T0's spirit; should not occur in practice)
    return float(np.max(ok) / abs(np.log(alpha)))


@dataclass
class SAResult:
    design: np.ndarray
    weights: np.ndarray
    psi_I_log: float
    n_iters: int
    n_reheats: int
    hit_N_max: bool  # always True under this algorithm (N_max is now the only stopping criterion -- see module docstring)
    final_temp: float
    T0: float
    stepsize: float
    alpha: float
    trace: list = field(default_factory=list)


def sa_optimize(
    s: int,
    n: int,
    theta_r: np.ndarray,
    delta_r: np.ndarray,
    W: Optional[np.ndarray] = None,
    stepsize: float = STEPSIZE_DEFAULT,
    alpha: float = ALPHA_DEFAULT,
    K_freeze: int = 1000,
    N_max: int = 200_000,
    seed: int = 0,
    verbose: bool = False,
    trace_every: Optional[int] = None,
    T0_random_walk_N: int = 100,
    T0_outlier_cutoff: float = 100.0,
) -> SAResult:
    """
    v3 (revision 2) SA construction of a Bayesian I-optimal design --
    matches `Bayesian_I_optimal_SA.m` structurally (see module docstring for
    the precise, deliberate substitution of `t < N_max` for `time <
    max_time`, and every other point-by-point alignment decision).

    Outer loop: `while total_iter < N_max` (stand-in for `while time <
    max_time`) -- reheats indefinitely, no cap (C_max removed).
    Inner loop: `while no_accept <= K_freeze and total_iter < N_max` --
    exits/reheats on the (K_freeze+1)-th consecutive non-accept (exact
    MATLAB match, see module docstring point on the off-by-one).
    """
    rng = np.random.default_rng(seed)
    if W is None:
        W = build_W_stack(s, theta_r, delta_r)

    X0 = rng.dirichlet(np.ones(s), size=n)
    weights = np.full(n, 1.0 / n)

    T0 = random_walk_T0(s, n, theta_r, delta_r, W, X0, rng, stepsize,
                         N=T0_random_walk_N, outlier_cutoff=T0_outlier_cutoff, alpha=alpha)

    crit = LogBayesCriterion(X0, weights, theta_r, delta_r, s, W=W)
    current_val = crit.value()
    global_best_X = crit.X.copy()
    global_best_val = current_val

    temp = T0
    total_iter = 0
    n_reheats = 0
    trace: list = []

    while total_iter < N_max:
        no_accept = 0
        while no_accept <= K_freeze and total_iter < N_max:
            total_iter += 1

            k = int(rng.integers(0, n))
            i = int(rng.integers(0, s))
            x_new = cox_wraparound_move(crit.X[k], i, stepsize, rng)
            new_val = crit.propose(k, x_new)

            accepted = False
            if new_val <= current_val:
                accepted = True
            elif np.isfinite(new_val) and rng.random() < np.exp(-(new_val - current_val) / temp):
                accepted = True

            if accepted:
                crit.commit(k, x_new)
                current_val = new_val
                no_accept = 0
            else:
                no_accept += 1

            if current_val < global_best_val:
                global_best_val = current_val
                global_best_X = crit.X.copy()

            if trace_every and total_iter % trace_every == 0:
                trace.append((total_iter, current_val, global_best_val, accepted))

            temp *= alpha

        n_reheats += 1
        temp = T0

        if verbose:
            print(f"  reheat {n_reheats}: iters={total_iter} best={global_best_val:.6f}")

    return SAResult(
        design=global_best_X, weights=weights, psi_I_log=global_best_val,
        n_iters=total_iter, n_reheats=n_reheats, hit_N_max=True,
        final_temp=temp, T0=T0, stepsize=stepsize, alpha=alpha,
        trace=trace,
    )
