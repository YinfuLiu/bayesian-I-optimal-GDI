"""
Dirichlet-simplex moments core.

Ported verbatim (unchanged) from ../bayesian_theta_simulation/moments.py, in
turn ported from an earlier version of moments.py. This module
is pure Dirichlet-simplex integral machinery with no dependency on the model
version (CE vs SA, plain-average vs log-average criterion) or on the process
variable A -- it needed no changes to serve GDI_Bayesian_thetadelta_SA_v1.tex,
Section 2, which restates the same Phi(a) and its log-moments unchanged from
the companion document ("unchanged here and not re-derived").

  eq. (6)  Phi(a_1,...,a_s) := int_chi P_1^a_1 ... P_s^a_s dP
                              = prod_i Gamma(a_i+1) / Gamma(tot),  tot=s+sum_i a_i

  eq. (7)  int (prod_m P_m^a_m) log P_k dx = dPhi/da_k (a)
                = Phi(a) * [psi_D(a_k+1) - psi_D(tot)]

  eq. (8)  int (prod_m P_m^a_m) log P_k log P_l dx = d^2Phi/(da_k da_l) (a)

The .tex document writes eq. (8) as

    Phi(a) * { [psi_D(a_k+1)-psi_D(tot)] * [psi_D(a_l+1)-psi_D(tot)]
               + 1_{k=l} * (psi_D'(a_k+1) - psi_D'(tot)) }

which gates the *entire* second term by the indicator 1_{k=l}. That is not the
correct second partial derivative of Phi: differentiating eq. (7) once more
(product rule, d/da_l of Phi(a)*[psi_D(a_k+1)-psi_D(tot)]) gives

    d^2Phi/(da_k da_l) = dPhi/da_l * [psi_D(a_k+1)-psi_D(tot)]
                          + Phi(a) * d/da_l[psi_D(a_k+1) - psi_D(tot)]
                        = Phi(a) * [psi_D(a_k+1)-psi_D(tot)] * [psi_D(a_l+1)-psi_D(tot)]
                          + Phi(a) * ( 1_{k=l}*psi_D'(a_k+1) - psi_D'(tot) ),

since d(tot)/da_l = 1 for *every* l (tot sums over all s coordinates,
regardless of k), so the "-psi_D'(tot)" piece survives even when k != l; only
the "+psi_D'(a_k+1)" piece (from d/da_l[psi_D(a_k+1)], nonzero only if l==k) is
gated by the indicator. This matches the standard Dirichlet log-moment identity
Cov(log P_k, log P_l) = -psi_D'(tot) for k != l (a textbook result) and the
Monte Carlo check in ../verify_dirichlet_closed_form.py. The same bug (and the
same fix) was independently confirmed twice before for this project's other
GDI_Ioptimal_theta_dirichlet_v2/v4 documents, and is present again here and in
../simulation_code/gdi_misspec_core.py's dirichlet_moment -- see AUDIT.md
Section 1 for the numeric confirmation against Monte Carlo (~6.6% relative
error from the uncorrected formula on a representative case).

All a_i must be > -1 for convergence.
"""
from __future__ import annotations

import numpy as np
from scipy.special import digamma, gammaln, polygamma


def _check_exponents(a: np.ndarray) -> None:
    if np.any(a <= -1.0):
        raise ValueError(f"all Dirichlet exponents must exceed -1; got {a}")


def _total(a: np.ndarray) -> np.ndarray:
    """tot = s + sum_m a_m, s = a.shape[-1] (eq. 6 denominator argument)."""
    s = a.shape[-1]
    return s + np.sum(a, axis=-1)


def phi(a) -> np.ndarray:
    """Phi(a_1,...,a_s), eq. (6). a: array-like, shape (..., s)."""
    a = np.asarray(a, dtype=float)
    _check_exponents(a)
    log_num = np.sum(gammaln(a + 1.0), axis=-1)
    log_den = gammaln(_total(a))
    return np.exp(log_num - log_den)


def phi_log1(a, k: int) -> np.ndarray:
    """int (prod P_m^a_m) log P_k dx, eq. (7). Equals d Phi/d a_k."""
    a = np.asarray(a, dtype=float)
    _check_exponents(a)
    sigma = _total(a)
    bracket = digamma(a[..., k] + 1.0) - digamma(sigma)
    return phi(a) * bracket


def phi_log2(a, k: int, l: int) -> np.ndarray:
    """int (prod P_m^a_m) log P_k log P_l dx, eq. (8), corrected (see module docstring)."""
    a = np.asarray(a, dtype=float)
    _check_exponents(a)
    sigma = _total(a)
    bracket_k = digamma(a[..., k] + 1.0) - digamma(sigma)
    bracket_l = digamma(a[..., l] + 1.0) - digamma(sigma)
    extra = -polygamma(1, sigma)
    if k == l:
        extra = extra + polygamma(1, a[..., k] + 1.0)
    return phi(a) * (bracket_k * bracket_l + extra)


def phi_multi_log_moment(a, logs1=(), logs2=()) -> np.ndarray:
    """
    General bilinear extension of eq. (7)/(8) used throughout core.py.

    Returns  E[ (prod_m P_m^a_m) * (sum_{k in logs1} log P_k) * (sum_{l in logs2} log P_l) ]
    (an *integral* over chi, not a probabilistic expectation), where logs1/logs2
    are each tuples of 0 or 2 simplex-coordinate indices, since every log-factor
    in the GDI sensitivity vector (eq. 2) is either absent or of the form
    log(P_i P_j) = log P_i + log P_j. Not itself a numbered equation in the
    .tex document; it is the direct bilinear (sum-of-cross-terms) combination
    of eq. (7) and the corrected eq. (8) above, by linearity of the integral.
    """
    a = np.asarray(a, dtype=float)
    if len(logs1) == 0 and len(logs2) == 0:
        return phi(a)
    if len(logs1) == 0:
        logs1, logs2 = logs2, logs1
    if len(logs2) == 0:
        total = np.zeros(a.shape[:-1])
        for k in logs1:
            total = total + phi_log1(a, k)
        return total
    total = np.zeros(a.shape[:-1])
    for k in logs1:
        for l in logs2:
            total = total + phi_log2(a, k, l)
    return total
