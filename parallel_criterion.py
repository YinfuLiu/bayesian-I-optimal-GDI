"""The Bayesian criterion of core.LogBayesCriterion with the R prior draws split over worker processes.

Every per-draw quantity of core.LogBayesCriterion (f-vectors, M^-1, the rank-2 Woodbury update, the 2x2
singularity check, trace(M^-1 W)) depends on its own draw r only. Each worker process therefore holds an
UNMODIFIED core.LogBayesCriterion for a contiguous block of draws; the main process collects the R traces in
the original order and forms Psi = mean_r log trace_r - log V_chi over the full array, exactly as
core.LogBayesCriterion._log_average_from_trace does. A move is rejected as near-singular if any draw in any
block is near-singular, as in the original. So the search path (same seed) is the same as with one process.

Use:  import parallel_criterion; parallel_criterion.install(n_workers)   # before run_adaptive.run_start
Wall times of starts run this way are not comparable with single-process starts.
"""
from __future__ import annotations
import os, signal, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import multiprocessing as mp
import numpy as np

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bayesian_thetadelta_SA_adaptive")


def _worker(conn):
    sys.path.insert(0, CODE)
    import core
    signal.signal(signal.SIGINT, signal.SIG_IGN)            # Ctrl+C is handled by the main process
    conn.send("ready")
    crit, last = None, None
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):                         # the process that runs the start is gone
            return
        op = msg[0]
        if op == "init":
            _, X, w, th, de, s, W = msg
            crit, last = core.LogBayesCriterion(X, w, th, de, s, W=W), None
            conn.send(crit.trace_MinvW)
        elif op == "propose":
            _, k, x = msg
            inter = crit._woodbury_intermediates(k, x)
            last = (k, x.tobytes(), inter)
            conn.send(None if inter is None else crit.trace_MinvW - inter["trace_delta"])
        elif op == "commit":
            _, k, x = msg
            if last is not None and last[0] == k and last[1] == x.tobytes():
                inter = last[2]                         # same inputs as the last proposal -> same values
                crit._woodbury_intermediates = lambda k_, x_, _i=inter: _i
                try:
                    crit.commit(k, x)
                finally:
                    del crit._woodbury_intermediates
            else:
                crit.commit(k, x)
            last = None
            conn.send(crit.trace_MinvW)
        elif op == "stop":
            conn.close()
            return


class _Pool:
    def __init__(self, n):
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for _ in range(n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b,), daemon=True)
            p.start()
            b.close()                                       # so a dead worker gives an error here, not a hang
            self.conns.append(a)
            self.procs.append(p)
        for c, p in zip(self.conns, self.procs):            # a worker that dies while it starts gives an error
            while not c.poll(1):
                if not p.is_alive():
                    raise RuntimeError(f"a draw worker ended while starting (exit code {p.exitcode}); out of memory?")
            c.recv()

    def ask(self, msgs):
        for c, m in zip(self.conns, msgs):
            c.send(m)
        return [c.recv() for c in self.conns]

    def close(self):
        for c in self.conns:
            c.close()
        for p in self.procs:
            p.terminate()
            p.join(10)


_POOL = None
_N = 1


def shutdown():
    """End the draw workers; the next ParallelLogBayesCriterion starts new ones."""
    global _POOL
    if _POOL is not None:
        pool, _POOL = _POOL, None
        pool.close()


class ParallelLogBayesCriterion:
    """Drop-in for core.LogBayesCriterion as used by sa_adaptive: X, value(), propose(), commit()."""

    def __init__(self, X, weights, theta_r, delta_r, s, W=None):
        import core
        global _POOL
        if _POOL is None:
            _POOL = _Pool(_N)
        theta_r, delta_r = np.asarray(theta_r, dtype=float), np.asarray(delta_r, dtype=float)
        if W is None:
            W = core.build_W_stack(s, theta_r, delta_r)
        R = theta_r.shape[0]
        edges = np.linspace(0, R, len(_POOL.conns) + 1).round().astype(int)
        self.blocks = list(zip(edges[:-1], edges[1:]))
        self.X = np.atleast_2d(np.asarray(X, dtype=float)).copy()
        self.weights = np.asarray(weights, dtype=float)
        self.log_Vchi = float(np.log(core.V_chi(s)))
        parts = _POOL.ask([("init", self.X, self.weights, theta_r[a:b], delta_r[a:b], s, W[a:b])
                           for a, b in self.blocks])
        self.trace_MinvW = np.concatenate(parts)

    @property
    def n(self):
        return self.X.shape[0]

    def _log_average_from_trace(self, trace_vals):            # identical to core.LogBayesCriterion
        if not np.all(np.isfinite(trace_vals)) or np.any(trace_vals <= 0):
            return np.inf
        return float(np.mean(np.log(trace_vals))) - self.log_Vchi

    def value(self):
        return self._log_average_from_trace(self.trace_MinvW)

    def propose(self, k, x_new):
        x_new = np.asarray(x_new, dtype=float)
        parts = _POOL.ask([("propose", k, x_new)] * len(self.blocks))
        if any(p is None for p in parts):
            return np.inf
        return self._log_average_from_trace(np.concatenate(parts))

    def commit(self, k, x_new):
        x_new = np.asarray(x_new, dtype=float)
        # each worker runs the unmodified core.LogBayesCriterion.commit (incl. its refresh) and returns its traces
        self.trace_MinvW = np.concatenate(_POOL.ask([("commit", k, x_new)] * len(self.blocks)))
        self._pending = None
        self.X[k] = x_new


def install(n_workers):
    """Make sa_adaptive (and sa_optimize) use the parallel criterion with n_workers processes."""
    global _N
    _N = int(n_workers)
    sys.path.insert(0, CODE)
    import sa_adaptive, sa_optimize
    sa_adaptive.LogBayesCriterion = ParallelLogBayesCriterion
    sa_optimize.LogBayesCriterion = ParallelLogBayesCriterion
