"""
Core closed-form machinery for the GDI model-misspecification robustness study.

Reuses, without re-deriving, the validated closed-form Dirichlet-integral
formulas of this project (see verify_dirichlet_closed_form.py and
GDI_Ioptimal_theta_dirichlet_v4.tex, eqs. 4-6):

    Phi(a)                         = int_chi  prod_m P_m^{a_m}            dP
    dirichlet_moment(a,[k])        = int_chi  prod_m P_m^{a_m} log P_k    dP
    dirichlet_moment(a,[k,l])      = int_chi  prod_m P_m^{a_m} log P_k log P_l dP

Every sensitivity-vector entry of every model considered here (FULL, AV, ADD,
FG, ID -- Table 1 of Moral, Vishwakarma, Connolly, Byrne, Hurley, Finn & Brophy,
arXiv:2212.06052, "Going beyond richness") is, for a *fixed* numeric psi=(theta,
interaction-parameter values), a finite sum of terms of the form

    coef * P_1^{a_1} ... P_s^{a_s} * log(P_k)      (0 or 1 log factor)

so the integral of the *product* of any two such entries over the simplex is
again a finite sum of dirichlet_moment(...) evaluations -- no numerical
integration over chi is needed anywhere in this file.
"""
import numpy as np
from scipy.special import gammaln, digamma, polygamma
from itertools import combinations

# ---------------------------------------------------------------------------
# Term / component representation and closed-form integration
# ---------------------------------------------------------------------------

class Term:
    __slots__ = ("coef", "a", "log_idx")
    def __init__(self, coef, a, log_idx=None):
        self.coef = coef
        self.a = np.asarray(a, dtype=float)
        self.log_idx = log_idx  # None, or a single species index (0-based)

def dirichlet_moment(a, log_idx_list, s):
    """Closed-form int_chi prod P_m^{a_m} * (log factors) dP, eqs. (4)-(6)."""
    a = np.asarray(a, dtype=float)
    tot = s + a.sum()
    logPhi = gammaln(a + 1.0).sum() - gammaln(tot)
    Phi = np.exp(logPhi)
    if len(log_idx_list) == 0:
        return Phi
    if len(log_idx_list) == 1:
        k = log_idx_list[0]
        return Phi * (digamma(a[k] + 1.0) - digamma(tot))
    if len(log_idx_list) == 2:
        k, l = log_idx_list
        psik = digamma(a[k] + 1.0) - digamma(tot)
        psil = digamma(a[l] + 1.0) - digamma(tot)
        extra = (polygamma(1, a[k] + 1.0) - polygamma(1, tot)) if k == l else 0.0
        return Phi * (psik * psil + extra)
    raise ValueError("at most 2 log factors are ever needed for this model class")

def component_integral(comp1, comp2, s):
    """int_chi comp1(P) * comp2(P) dP for two sensitivity-vector entries
    (each a list of Term), by expanding the product term-by-term."""
    total = 0.0
    for t1 in comp1:
        for t2 in comp2:
            a = t1.a + t2.a
            logs = [x for x in (t1.log_idx, t2.log_idx) if x is not None]
            total += t1.coef * t2.coef * dirichlet_moment(a, logs, s)
    return total

def eval_component(comp, P):
    """Numeric value of a sensitivity-vector entry at a mixture point P (finite sum, no integration)."""
    val = 0.0
    for t in comp:
        term = t.coef * np.prod(P ** t.a)
        if t.log_idx is not None:
            term *= np.log(P[t.log_idx])
        val += term
    return val

def unit(s, i, power=1.0):
    a = np.zeros(s)
    a[i] = power
    return a

# ---------------------------------------------------------------------------
# Model builders: each returns a list of "components" (sensitivity-vector
# entries), each component itself a list of Term.  Order convention:
#   [ beta_1, ..., beta_s,  <interaction-magnitude param(s)>, theta ]
# theta is always the LAST component when the model has a free theta.
# ---------------------------------------------------------------------------

def build_ID(s):
    """g = sum beta_i P_i.  No interactions, no theta."""
    comps = [[Term(1.0, unit(s, i))] for i in range(s)]
    return comps, []   # no ψ beyond beta (which never matters for I)

def build_FULL(s, theta, delta):
    """g = sum beta_i P_i + sum_{i<j} delta_ij (P_i P_j)^theta.
    delta: dict (i,j)->value, i<j, 0-based."""
    pairs = list(combinations(range(s), 2))
    comps = [[Term(1.0, unit(s, i))] for i in range(s)]
    for (i, j) in pairs:
        comps.append([Term(1.0, unit(s, i, theta) + unit(s, j, theta))])
    theta_comp = []
    for (i, j) in pairs:
        d = delta[(i, j)]
        a = unit(s, i, theta) + unit(s, j, theta)
        theta_comp.append(Term(d, a, i))
        theta_comp.append(Term(d, a, j))
    comps.append(theta_comp)
    return comps, pairs

def build_AV(s, theta, delta_scalar):
    """g = sum beta_i P_i + delta * sum_{i<j} (P_i P_j)^theta  (Table 1, AV)."""
    pairs = list(combinations(range(s), 2))
    comps = [[Term(1.0, unit(s, i))] for i in range(s)]
    interact_comp = [Term(1.0, unit(s, i, theta) + unit(s, j, theta)) for (i, j) in pairs]
    comps.append(interact_comp)
    theta_comp = []
    for (i, j) in pairs:
        a = unit(s, i, theta) + unit(s, j, theta)
        theta_comp.append(Term(delta_scalar, a, i))
        theta_comp.append(Term(delta_scalar, a, j))
    comps.append(theta_comp)
    return comps, pairs

def build_ADD(s, theta, lam):
    """g = sum beta_i P_i + sum_{i<j} (lam_i+lam_j)(P_i P_j)^theta  (Table 1, ADD).
    lam: length-s array."""
    pairs = list(combinations(range(s), 2))
    comps = [[Term(1.0, unit(s, i))] for i in range(s)]
    for k in range(s):
        # d g / d lambda_k = sum_{j != k} (P_k P_j)^theta
        terms = []
        for j in range(s):
            if j == k:
                continue
            i, jj = (k, j) if k < j else (j, k)
            a = unit(s, i, theta) + unit(s, jj, theta)
            terms.append(Term(1.0, a))
        comps.append(terms)
    theta_comp = []
    for (i, j) in pairs:
        coef = lam[i] + lam[j]
        a = unit(s, i, theta) + unit(s, j, theta)
        theta_comp.append(Term(coef, a, i))
        theta_comp.append(Term(coef, a, j))
    comps.append(theta_comp)
    return comps, pairs

def build_FG(s, theta, omega, groups):
    """g = sum beta_i P_i + sum_{q<=r} omega_qr * sum_{i in FGq,j in FGr,i<j} (P_i P_j)^theta.
    groups: length-s array of group labels 0..T-1. omega: dict (q,r)->value, q<=r."""
    T = len(set(groups))
    comps = [[Term(1.0, unit(s, i))] for i in range(s)]
    grp_pairs = sorted(set((min(q, r), max(q, r)) for q in range(T) for r in range(T)))
    for (q, r) in grp_pairs:
        terms = []
        for i, j in combinations(range(s), 2):
            gi, gj = groups[i], groups[j]
            if (min(gi, gj), max(gi, gj)) == (q, r):
                terms.append(Term(1.0, unit(s, i, theta) + unit(s, j, theta)))
        comps.append(terms)
    theta_comp = []
    for i, j in combinations(range(s), 2):
        q, r = groups[i], groups[j]
        coef = omega[(min(q, r), max(q, r))]
        a = unit(s, i, theta) + unit(s, j, theta)
        theta_comp.append(Term(coef, a, i))
        theta_comp.append(Term(coef, a, j))
    comps.append(theta_comp)
    return comps, grp_pairs

# ---------------------------------------------------------------------------
# Information matrix, moments matrix, I-criterion
# ---------------------------------------------------------------------------

def W_matrix(comps, s):
    p = len(comps)
    W = np.zeros((p, p))
    for a in range(p):
        for b in range(a, p):
            val = component_integral(comps[a], comps[b], s)
            W[a, b] = W[b, a] = val
    return W

def f_vector(comps, P):
    return np.array([eval_component(c, P) for c in comps])

def M_matrix(comps, design_P, weights):
    p = len(comps)
    M = np.zeros((p, p))
    for P, w in zip(design_P, weights):
        f = f_vector(comps, P)
        M += w * np.outer(f, f)
    return M

def I_criterion(comps, design_P, weights, s, ridge=1e-10):
    W = W_matrix(comps, s)
    M = M_matrix(comps, design_P, weights)
    Vchi = np.exp(gammaln(s) * 0.0 - gammaln(s))  # 1/(s-1)!  == 1/Gamma(s)
    Vchi = 1.0 / np.exp(gammaln(s))
    p = M.shape[0]
    Minv = np.linalg.inv(M + ridge * np.eye(p))
    return np.trace(Minv @ W) / Vchi
