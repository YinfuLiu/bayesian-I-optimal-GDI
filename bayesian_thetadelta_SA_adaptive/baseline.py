"""
The Section-7 matched-run reference design: the {s,2} simplex-lattice, each
point replicated exactly k=2 times (n=2m runs, m=s+C(s,2) lattice points).

Reference: GDI_Bayesian_thetadelta_SA_v1.tex, Section 7.

DEVIATION FROM THE LITERAL TEXT (found and fixed during this task; see
report.md): the plain k=2-replicated {s,2} lattice is exactly rank-deficient
by 1 for this model, for every s -- not a numerical accident. Replication
does not add rank (M=sum w_k f_k f_k^T depends only on which DISTINCT points
are used and their weights, not on how many literal runs each is replicated
into), and the lattice has only m=s+C(s,2) distinct points, one short of
q=s+C(s,2)+1=m+1 (eq. psi) -- this is *why* eq.(n-exact) notes "m=q-1" in the
first place. Confirmed empirically for all 7 grid s values (this session):
rank(f at the m lattice points) = m = q-1 for every s, regardless of theta,
delta (checked at generic, non-degenerate delta -- delta=0 is a separate,
misleading degeneracy: it trivially zeroes the theta-sensitivity row of f
for ANY design, which is a property of delta=0, not of the lattice).

This recurs the same rank-1 deficiency already found and fixed (by adding
the centroid as an (m+1)-th point) for the *previous*, coordinate-exchange
document's continuous-measure lattice baseline (../bayesian_theta_simulation/
AUDIT.md Section 2) -- but here n is *fixed* at exactly 2m (must match the SA
design's run count exactly, Section 7's new hard requirement), so simply
*adding* a (m+1)-th point at its own 2 replicates (giving n=2m+2) is not
allowed. Instead: one of the m lattice points is demoted from k=2 to k=1
replicate, freeing exactly the 1 run needed to give the centroid 1 replicate
-- n stays exactly 2m; confirmed to restore full rank q for every s in
{3,4,5,6,8,10} (m+1 distinct points spanning q dimensions -- verified
numerically, this session). The demoted point is, by an arbitrary but fixed
and documented rule, the *last* pairwise midpoint (pair_index(s)[-1]).

s=2 special case (as in the previous document): for s=2, m=3 and the
centroid (1/2,1/2) *is* the (only) pairwise midpoint -- adding it is not
adding a new point at all, so the deficiency is not fixed. As before, s=2
uses one further, deliberately asymmetric interior point, (0.75,0.25)
(confirmed full rank 4, this session), taking the freed replicate slot
instead of the centroid.

Weight convention: every point's weight is (its replicate count)/n, i.e.
2/n=1/m for the m-1 "full" points and 1/n for the two "half" points (the
demoted lattice point and the added point) -- as close to the literal
spec's uniform w_i=1/m as possible given the rank fix, not uniform over all
m+1 points.
"""
from __future__ import annotations

from itertools import combinations
from typing import Tuple

import numpy as np


def _lattice_vertices_midpoints(s: int) -> Tuple[np.ndarray, np.ndarray]:
    vertices = np.eye(s)
    pairs = list(combinations(range(s), 2))
    midpoints = np.zeros((len(pairs), s))
    for idx, (i, j) in enumerate(pairs):
        midpoints[idx, i] = 0.5
        midpoints[idx, j] = 0.5
    return vertices, midpoints


def m_points(s: int) -> int:
    """m = s + C(s,2) lattice points (eq. n-exact)."""
    return s + s * (s - 1) // 2


def matched_run_lattice(s: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    The Section-7 baseline design, rank-fixed (see module docstring).

    Returns (X, weights): X shape (n,s) with n=2*m_points(s) (matches
    n_from_table(s) in run_grid.py exactly), weights summing to 1.
    """
    m = m_points(s)
    n = 2 * m

    if s == 2:
        vertices, midpoints = _lattice_vertices_midpoints(s)  # 1 midpoint == centroid
        extra_point = np.array([[0.75, 0.25]])
        X = np.concatenate([
            np.repeat(vertices, 2, axis=0),   # 2 vertices x 2 reps = 4 rows
            midpoints,                         # 1 row (demoted from 2 reps to 1)
            extra_point,                       # 1 row
        ], axis=0)
    else:
        vertices, midpoints = _lattice_vertices_midpoints(s)
        centroid = np.full((1, s), 1.0 / s)
        X = np.concatenate([
            np.repeat(vertices, 2, axis=0),        # s vertices x 2 reps
            np.repeat(midpoints[:-1], 2, axis=0),  # (C(s,2)-1) midpoints x 2 reps
            midpoints[-1:],                         # last midpoint, demoted to 1 rep
            centroid,                                # 1 rep
        ], axis=0)

    assert X.shape[0] == n, f"internal error: built {X.shape[0]} runs, expected n=2m={n}"
    # Exact-design convention: n runs (rows), each weight 1/n -- replication is
    # already encoded by a point appearing as multiple rows, so weights are
    # simply uniform over rows (NOT a separate per-point replicate-count scaling).
    weights = np.full(n, 1.0 / n)
    return X, weights


def matched_run_design_q(s: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    v3 baseline (GDI_Bayesian_thetadelta_SA_v3.md Section 5.3): the {s,2}
    simplex-lattice plus one centroid point, exactly q = m_points(s)+1 =
    s+C(s,2)+1 distinct points, weight 1/q each, NO replication.

    This is simpler than `matched_run_lattice` above (v1's k=2-replicated,
    rank-patched design): v1 needed the k=2/demote-one-point/add-centroid
    compromise only because n was *fixed* at 2m by that grid's spec, leaving
    no room to add a genuinely new (m+1)-th point without changing n. Here
    n:=q exactly (v3 Section 5.3), so the centroid can simply be added
    outright as an (m+1)-th distinct point -- no demotion, no replication --
    which was already established (this project's v1 baseline work) to
    restore full rank q for every grid s value at generic, non-degenerate
    delta (adding a genuinely new distinct point raises rank by 1 from the
    lattice's own m=q-1).

    s=2 exception (same reasoning as v1): the lattice's one pairwise midpoint
    (0.5,0.5) already IS the centroid, so it does not add a new point --
    (0.75,0.25) is used instead to reach q=4 distinct points.
    """
    vertices, midpoints = _lattice_vertices_midpoints(s)
    if s == 2:
        extra_point = np.array([[0.75, 0.25]])
        X = np.concatenate([vertices, midpoints, extra_point], axis=0)
    else:
        centroid = np.full((1, s), 1.0 / s)
        X = np.concatenate([vertices, midpoints, centroid], axis=0)

    q = m_points(s) + 1
    assert X.shape[0] == q, f"internal error: built {X.shape[0]} points, expected q={q}"
    weights = np.full(q, 1.0 / q)
    return X, weights
