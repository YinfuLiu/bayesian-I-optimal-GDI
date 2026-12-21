"""
No-A, vectorized + incremental Bayesian I-optimality engine (log-average criterion).

Reference: GDI_Bayesian_thetadelta_SA_v1.tex, Sections 2, 4.3.

  eq. (1)  g(x;phi) = sum_i beta_i P_i + sum_{i<j} delta_ij (P_iP_j)^theta
  eq. (2)  f(x;psi) = [P_1,...,P_s, (P_1P_2)^theta,...,(P_{s-1}P_s)^theta,
                       sum_{i<j} delta_ij (P_iP_j)^theta log(P_iP_j)]^T
  eq. (MW) M(xi;psi) = sum_k w_k f(x_k;psi) f(x_k;psi)^T,  W(psi) = int_chi f f^T dx
  eq. (I)  I(xi;psi) = (1/V(chi)) tr[M(xi;psi)^-1 W(psi)],  V(chi) = 1/Gamma(s)
  eq. (log-bayes)  Psi_I^log(xi) ~= (1/R) sum_r log(tr[M(xi;psi^(r))^-1 W(psi^(r))]) - log V(chi)

This module is almost entirely ported unchanged from
../bayesian_theta_simulation/core.py (model eq.(1)/(2) here are identical to
that document's eq.(f-general); Section 2 of this document explicitly states
the Dirichlet-integral machinery "is unchanged here and not re-derived"). The
only genuinely new piece is `LogBayesCriterion`, replacing the old
`BayesCriterion`:
  - averages log(trace(...)) instead of trace(...) directly (eq. log-bayes,
    Section 4.3: "a genuinely different (smaller, more conservative) quantity"
    from the old document's plain-average Psi_I -- NOT a drop-in rename);
  - maintains M^-1 incrementally via the Sherman-Morrison rank-1x2 update
    (Section 5.3's "further, optional acceleration") rather than a fresh
    O(q^3) solve per proposal, WITH periodic refresh from a from-scratch
    solve to bound floating-point drift -- required for performance here
    (not optional in practice): SA needs up to N_max=5,000,000 proposals per
    scenario (Section 5.6, Very loose tier) x R=128 psi-draws each; a fresh
    O(q^3) solve per proposal was benchmarked (this session) at ~10ms for
    q=56,R=128 (s=10), i.e. ~14 hours for one scenario alone at N_max --
    infeasible for a 224-scenario overnight grid. The Sherman-Morrison
    update reduces the per-proposal cost to O(q^2) (two matrix-vector
    products instead of a matrix solve), validated against the from-scratch
    solve in this session before being used for the real grid (see
    report.md).
  - the rcond(M)<1e-15 singularity tolerance (Section 5.6, fixed across all
    threshold tiers) is approximated, for the same performance reason, by
    the Sherman-Morrison update's own denominator terms (which -> 0 exactly
    when the rank-1 update pushes M toward singularity) rather than a
    separate eigenvalue-based rcond computation on every proposal -- see
    LogBayesCriterion docstring for the precise criterion and report.md for
    why this is a reasonable proxy at rcond~1e-15 (the two failure modes
    are practically indistinguishable at that threshold in double precision).

Reuse audit (see report.md for the full writeup): `build_FULL`/`Term` are
imported unmodified from ../simulation_code/gdi_misspec_core.py (structure
only, never calls the buggy dirichlet_moment -- no correctness risk).
`dirichlet_moment`/`component_integral`/`W_matrix` are reimplemented here
(not imported from gdi_misspec_core.py) on top of the corrected moments.py,
exactly as in ../bayesian_theta_simulation/core.py -- confirmed that file's
version already uses the corrected two-log-factor formula, so it is ported
unchanged rather than re-fixed.
"""
from __future__ import annotations

import os
import sys
from itertools import combinations
from typing import Dict, List, Tuple

import numpy as np
from scipy.special import gammaln

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "simulation_code"))
from gdi_misspec_core import Term, build_FULL, unit  # noqa: E402  (structure only, no bug -- see docstring)

import moments

# ---------------------------------------------------------------------------
# Shape helpers
# ---------------------------------------------------------------------------

def build_pairs(s: int) -> List[Tuple[int, int]]:
    """Canonical (i,j), i<j pair ordering -- must match build_FULL's internal
    `combinations(range(s), 2)` ordering exactly."""
    return list(combinations(range(s), 2))


def n_pairs(s: int) -> int:
    return s * (s - 1) // 2


def q_dim(s: int) -> int:
    """eq. (psi): q = s + C(s,2) + 1."""
    return s + n_pairs(s) + 1


def V_chi(s: int) -> float:
    """eq. (I): V(chi) = 1/Gamma(s)."""
    return 1.0 / np.exp(gammaln(s))


# ---------------------------------------------------------------------------
# Corrected closed-form moments engine (ported unchanged from
# ../bayesian_theta_simulation/core.py; NOT gdi_misspec_core's buggy version)
# ---------------------------------------------------------------------------

def dirichlet_moment(a, log_idx_list, s: int) -> float:
    """Corrected closed-form int_chi prod P_m^{a_m} * (log factors) dP."""
    if len(log_idx_list) == 0:
        return float(moments.phi(a))
    if len(log_idx_list) == 1:
        return float(moments.phi_log1(a, log_idx_list[0]))
    if len(log_idx_list) == 2:
        k, l = log_idx_list
        return float(moments.phi_log2(a, k, l))
    raise ValueError("at most 2 log factors are ever needed for this model")


def component_integral(comp1: List[Term], comp2: List[Term], s: int) -> float:
    """
    int_chi comp1(P) * comp2(P) dP. Vectorized by grouping term-pairs by their
    (log_idx1, log_idx2) pattern and batching each group through a single
    moments.py call (see ../bayesian_theta_simulation/core.py for the
    original benchmark: ~4.8x faster than one dirichlet_moment call per
    term-pair, s=10: 0.70s -> 0.146s per W_matrix build).
    """
    groups: Dict[Tuple, List[Tuple[np.ndarray, float]]] = {}
    for t1 in comp1:
        for t2 in comp2:
            key = (t1.log_idx, t2.log_idx)
            groups.setdefault(key, []).append((t1.a + t2.a, t1.coef * t2.coef))

    total = 0.0
    for (l1, l2), items in groups.items():
        a_batch = np.array([a for a, _ in items])       # (n, s)
        coefs = np.array([c for _, c in items])          # (n,)
        logs1 = () if l1 is None else (l1,)
        logs2 = () if l2 is None else (l2,)
        vals = moments.phi_multi_log_moment(a_batch, logs1, logs2)  # (n,)
        total += float(np.sum(coefs * vals))
    return total


def W_matrix(comps: List[List[Term]], s: int) -> np.ndarray:
    """eq. (MW): W(psi) = int_chi f f^T dx, corrected closed form."""
    p = len(comps)
    W = np.zeros((p, p))
    for a in range(p):
        for b in range(a, p):
            val = component_integral(comps[a], comps[b], s)
            W[a, b] = W[b, a] = val
    return W


def build_W_stack(s: int, theta_r: np.ndarray, delta_r: np.ndarray) -> np.ndarray:
    """R matrices W(theta^(r),delta^(r)), independent of any design xi --
    built once per prior configuration and reused for every SA proposal."""
    pairs = build_pairs(s)
    R = theta_r.shape[0]
    q = q_dim(s)
    W = np.empty((R, q, q))
    for r in range(R):
        delta_dict: Dict[Tuple[int, int], float] = {p: float(delta_r[r, idx]) for idx, p in enumerate(pairs)}
        comps, _ = build_FULL(s, float(theta_r[r]), delta_dict)
        W[r] = W_matrix(comps, s)
    return W


# ---------------------------------------------------------------------------
# Fast vectorized eq.(2) evaluator
# ---------------------------------------------------------------------------

def f_tensor(X: np.ndarray, theta_r: np.ndarray, delta_r: np.ndarray, pairs: List[Tuple[int, int]]) -> np.ndarray:
    """
    eq. (2), batched over both a set of m design points and R (theta,delta)
    draws simultaneously, via numpy broadcasting only.

    X: (m,s) mixture points.  theta_r: (R,).  delta_r: (R,n_pairs).
    Returns F: (R,m,q), q = s + n_pairs + 1.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    m, s = X.shape
    i_idx = np.array([p[0] for p in pairs])
    j_idx = np.array([p[1] for p in pairs])

    Pi, Pj = X[:, i_idx], X[:, j_idx]                     # (m, n_pairs)
    prod = Pi * Pj                                         # (m, n_pairs)

    D = prod[None, :, :] ** theta_r[:, None, None]         # (R, m, n_pairs)
    # lim_{x->0+} x^theta * log(x) = 0 for theta>0, but IEEE float evaluates
    # 0**theta * log(0) as 0*(-inf) = nan; the lattice baseline sits exactly
    # on the simplex boundary, so this is hit routinely, not a rare corner case.
    with np.errstate(divide="ignore", invalid="ignore"):
        logPiPj = np.log(Pi) + np.log(Pj)
        log_term = D * logPiPj[None, :, :]
    log_term = np.where(np.isfinite(log_term), log_term, 0.0)
    T = np.sum(log_term * delta_r[:, None, :], axis=2)     # (R, m)

    Xb = np.broadcast_to(X, (theta_r.shape[0], m, s))
    return np.concatenate([Xb, D, T[:, :, None]], axis=2)  # (R, m, q)


# ---------------------------------------------------------------------------
# Log-average Bayesian criterion, incremental via Sherman-Morrison
# ---------------------------------------------------------------------------

_SINGULAR_REL_EIG_TOL = 1e-6  # see class docstring, "Singularity handling" and report_v3.md
_REFRESH_EVERY = 1            # commits between from-scratch Minv recomputation
# CHANGED for v3 (was 2000): at n=q (saturated designs), Minv is often
# severely ill-conditioned even for perfectly valid designs (see class
# docstring), and the joint rank-2 update's own per-step floating-point error
# was found (report_v3.md) to compound far faster in that regime than v1's
# well-conditioned n=2m case ever exercised -- drift went from ~0.02 after 50
# sequential commits to ~369 (completely unusable) after 100, with the old
# 2000-commit refresh interval. Refreshing every commit costs at most ~53ms
# (measured at s=10, q=56, the grid's most expensive case) and eliminates
# incremental drift entirely; acceptable given only ACCEPTED moves trigger
# it (most SA proposals are rejected and never call commit()) and N_max is
# 10x smaller under v3's Standard tier than v1's Very loose tier.


class LogBayesCriterion:
    """
    Psi_I^log(xi), eq. (log-bayes), for a specific exact design xi=(X,weights)
    and a fixed set of R (theta^(r),delta^(r)) draws + precomputed W stack.

    Maintains Minv(xi;psi^(r)) = M(xi;psi^(r))^-1 for all R simultaneously
    (not M itself), plus the running scalar trace(Minv@W) per r. `propose(k,
    x_new)` evaluates Psi_I^log as if run k were moved to x_new via a
    **joint** rank-2 Sherman-Morrison-Woodbury update -- but, since most SA
    proposals are rejected, it deliberately does NOT materialize the updated
    (R,q,q) Minv matrix, only the scalar trace(Minv_new@W) (an O(R q^2)
    matvec-heavy computation, not an O(R q^3) solve, and not an O(R q^2)
    *matrix* update either -- materializing the (R,q,q) update array was
    measured, empirically, to be the dominant cost: ~7-10ms/proposal purely
    from allocating/copying R=128 56x56 arrays at s=10, vs ~0.5-1ms for the
    scalar-trace-only path). `commit(k, x_new)` -- called only for *accepted*
    moves -- recomputes the same intermediates and *does* materialize the
    full Minv update this one time, since future proposals need the actual
    matrix. Every `_REFRESH_EVERY` commits, Minv is recomputed from scratch
    (from the maintained F tensor) to bound floating-point drift from the
    repeated incremental updates; trace(Minv@W) is refreshed at the same
    time, from the same fresh Minv.

    JOINT rank-2 update, not two sequential rank-1 steps (CHANGED for v3 --
    see report_v3.md "n=q singularity bug"): removing run k's old f-vector
    and adding its new one is done as ONE simultaneous low-rank-2 Woodbury
    update, not "remove old row" then "add new row using the intermediate
    inverse" as v1's implementation (and the v3 spec's own Section 4.4 text,
    inherited unchanged from earlier, non-saturated-n revisions) describes.
    Writing f_old, f_new for run k's old/new sensitivity vectors and
    U := [f_old, f_new] (q x 2), C := diag(-w_k, +w_k):

        M_new = M + U C U^T
        S := C^-1 + U^T Minv U                     (2x2, symmetric)
        Minv_new = Minv - (Minv U) S^-1 (Minv U)^T
        tr(Minv_new W) = tr(Minv W) - tr(S^-1 (U^T Minv W Minv U))

    This is mathematically equivalent to the sequential two-rank-1-step
    formula when both are well-defined, but the sequential version's
    intermediate step -- the inverse of M with ONLY run k's old point removed
    -- is a genuinely different, and at n=q (saturated design, v3 Section
    5.3) **provably always exactly singular** matrix: removing any one of
    exactly q points from a q-point, full-rank design leaves q-1 points,
    generically rank q-1 by construction, for every one of the R replicate
    psi-draws simultaneously. This is not a numerical edge case -- it was
    found (this session, sanity-checking the v3 grid before launch) to make
    the sequential update's own denominator (`1 - w_k f_old^T Minv f_old`,
    equivalently 1 minus run k's *leverage*, which is exactly 1 for every
    point in ANY saturated/exact-fit design by a standard design-theory
    identity) reject essentially every proposed move as "near-singular",
    even though the TRUE M_new was almost always comfortably non-singular
    (rcond 1e-6 to 1e-10, nowhere near the true 1e-15 threshold) -- see
    report_v3.md for the empirical diagnosis (2000/2000 sampled moves from a
    fresh random s=2,n=q=4 design all falsely rejected). The joint update
    above sidesteps this entirely: S depends on the NET effect of removing
    AND adding simultaneously, not on the (structurally singular at n=q)
    intermediate, and was validated (report_v3.md) to reproduce a from-
    scratch M_new^-1 to ~1e-6 to 1e-7 max absolute error even in this
    pathological near-saturated regime (looser than v1's ~1e-9, consistent
    with v1 never actually exercising near-saturated, more ill-conditioned
    designs).

    Singularity handling: the exact spec (Section 5.6/4.6) is rcond(M)<1e-15.
    The OLD (v1) approximation -- reject if the sequential update's own
    denominator is small in absolute terms -- is retired along with the
    sequential update itself (see above; it was not just imprecise but
    actively wrong at n=q). The new criterion checks S's own conditioning
    instead: reject if the ratio of S's smaller to larger eigenvalue
    (S is 2x2 and symmetric, so this is cheap and exact, no iterative solve)
    falls below `_SINGULAR_REL_EIG_TOL=1e-6`. This is NOT a direct estimate
    of rcond(M_new) -- empirically (report_v3.md) the two are only weakly
    correlated (log-log correlation ~0.33 on a 400-move sample) -- but it
    reliably distinguishes the genuinely problematic moves seen in that
    sample (true rcond(M_new) approaching 1e-15, eigenvalue-ratio ~1e-7) from
    the merely-tightly-but-validly-conditioned moves inherent to saturated
    n=q designs (true rcond 1e-6 to 1e-10, eigenvalue-ratio >= 1e-3 in every
    sampled case) -- chosen deliberately conservative (would reject some
    technically-still-valid rcond~1e-13 moves too) since erring toward
    rejecting a borderline-fine move is far cheaper than accepting a truly
    corrupted one.
    """

    def __init__(self, X, weights, theta_r: np.ndarray, delta_r: np.ndarray, s: int, W: np.ndarray = None):
        self.s = s
        self.pairs = build_pairs(s)
        self.theta_r = np.asarray(theta_r, dtype=float)
        self.delta_r = np.asarray(delta_r, dtype=float)
        self.weights = np.asarray(weights, dtype=float)
        self.log_Vchi = float(np.log(V_chi(s)))
        self.W = build_W_stack(s, self.theta_r, self.delta_r) if W is None else W
        self.R = self.theta_r.shape[0]

        self.X = np.atleast_2d(np.asarray(X, dtype=float)).copy()
        self.F = f_tensor(self.X, self.theta_r, self.delta_r, self.pairs)      # (R,n,q)
        self.Minv = self._fresh_minv()
        self.trace_MinvW = np.einsum('rij,rji->r', self.Minv, self.W)          # (R,)
        self._commits_since_refresh = 0

    @property
    def n(self) -> int:
        return self.X.shape[0]

    def _fresh_M(self) -> np.ndarray:
        Fw = self.F * self.weights[None, :, None]
        return np.einsum('rnp,rnq->rpq', Fw, self.F)

    def _fresh_minv(self) -> np.ndarray:
        M = self._fresh_M()
        return np.linalg.inv(M)

    def _f_row(self, x_row: np.ndarray) -> np.ndarray:
        """f(x_row; theta^(r), delta^(r)) for all R at once. Returns (R,q)."""
        F1 = f_tensor(x_row.reshape(1, -1), self.theta_r, self.delta_r, self.pairs)
        return F1[:, 0, :]

    def _woodbury_intermediates(self, k: int, x_new: np.ndarray):
        """
        Shared by propose() and commit(): the JOINT rank-2 Woodbury update
        (see class docstring for the v3 "n=q singularity bug" fix and why
        this replaced the old sequential two-rank-1-step version), WITHOUT
        materializing the (R,q,q) updated Minv. Returns None if any r's 2x2
        S matrix is near-singular (relative eigenvalue ratio <
        _SINGULAR_REL_EIG_TOL).
        """
        w_k = self.weights[k]
        f_old = self.F[:, k, :]          # (R,q)
        f_new = self._f_row(x_new)       # (R,q)
        Minv = self.Minv                 # (R,q,q)

        U = np.stack([f_old, f_new], axis=-1)              # (R,q,2)
        MinvU = np.einsum('rij,rjk->rik', Minv, U)          # (R,q,2)
        UtMinvU = np.einsum('rjk,rjl->rkl', U, MinvU)       # (R,2,2) = U^T Minv U

        Cinv = np.array([[-1.0 / w_k, 0.0], [0.0, 1.0 / w_k]])  # (2,2), C=diag(-w_k,+w_k)
        S = Cinv[None, :, :] + UtMinvU                      # (R,2,2), symmetric

        eig = np.linalg.eigvalsh(S)                         # (R,2) ascending, real (S symmetric)
        rel = np.min(np.abs(eig), axis=-1) / np.maximum(np.max(np.abs(eig), axis=-1), 1e-300)
        if np.any(rel < _SINGULAR_REL_EIG_TOL):
            return None
        Sinv = np.linalg.inv(S)                              # (R,2,2)

        WMinvU = np.einsum('rij,rjk->rik', self.W, MinvU)    # (R,q,2) = W @ (Minv U)
        T2 = np.einsum('rjk,rjl->rkl', MinvU, WMinvU)        # (R,2,2) = (Minv U)^T @ W @ (Minv U)
        trace_delta = np.einsum('rij,rji->r', Sinv, T2)      # (R,) = tr(Sinv @ T2)

        return dict(f_new=f_new, MinvU=MinvU, Sinv=Sinv, trace_delta=trace_delta)

    def _log_average_from_trace(self, trace_vals: np.ndarray) -> float:
        if not np.all(np.isfinite(trace_vals)) or np.any(trace_vals <= 0):
            return np.inf
        return float(np.mean(np.log(trace_vals))) - self.log_Vchi

    def value(self) -> float:
        """Current Psi_I^log(xi), eq. (log-bayes)."""
        return self._log_average_from_trace(self.trace_MinvW)

    def propose(self, k: int, x_new: np.ndarray) -> float:
        """
        Psi_I^log(xi) if run k were moved to x_new, without committing and
        without materializing an (R,q,q) matrix (see class docstring) --
        trace(Minv_new@W) = trace(Minv@W) - tr(Sinv @ T2) (joint rank-2
        Woodbury; the minus sign is the -M^-1 U S^-1 U^T M^-1 term).
        """
        inter = self._woodbury_intermediates(k, x_new)
        if inter is None:
            return np.inf
        trace_new = self.trace_MinvW - inter["trace_delta"]
        return self._log_average_from_trace(trace_new)

    def commit(self, k: int, x_new: np.ndarray) -> None:
        """
        Make the move to x_new for run k permanent: this is the one place
        the full (R,q,q) Minv update is actually materialized (only called
        for accepted moves, not for every trial -- see class docstring).
        Minv_new = Minv - (Minv U) Sinv (Minv U)^T (joint rank-2 Woodbury).
        """
        inter = self._woodbury_intermediates(k, x_new)
        if inter is None:
            raise RuntimeError("commit() called on a near-singular move; caller must not commit a rejected proposal")
        MinvU, Sinv = inter["MinvU"], inter["Sinv"]
        # (Minv U) Sinv (Minv U)^T, batched over R: (R,q,2)@(R,2,2)@(R,2,q) -> (R,q,q)
        MinvU_Sinv = np.einsum('rik,rkl->ril', MinvU, Sinv)              # (R,q,2)
        update = np.einsum('rik,rjk->rij', MinvU_Sinv, MinvU)            # (R,q,q)
        self.Minv = self.Minv - update
        self.trace_MinvW = self.trace_MinvW - inter["trace_delta"]
        self.F[:, k, :] = inter["f_new"]
        self.X[k] = x_new

        self._commits_since_refresh += 1
        if self._commits_since_refresh >= _REFRESH_EVERY:
            self.Minv = self._fresh_minv()
            self.trace_MinvW = np.einsum('rij,rji->r', self.Minv, self.W)
            self._commits_since_refresh = 0


def psi_I_log(X, weights, theta_r: np.ndarray, delta_r: np.ndarray, s: int, W: np.ndarray = None) -> float:
    """Non-incremental convenience wrapper: Psi_I^log(xi) for a fixed design.
    Used for one-off scoring (e.g. the matched-run lattice baseline)."""
    return LogBayesCriterion(X, weights, theta_r, delta_r, s, W=W).value()
