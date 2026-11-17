"""Smoothed aggregation AMG, port of preconditioners/SmoothedAggregationAMG.m."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from ..linalg import SymmetricTril, spd_factor, symmetrize

__all__ = ["SmoothedAggregationAMG", "aggregate"]


def strength(A, theta):
    """Symmetric strength graph: ``|a_ij| >= theta sqrt(|a_ii a_jj|)``, i != j."""
    d = np.abs(A.diagonal())
    C = sps.coo_array(A)
    i, j, v = C.row, C.col, C.data
    s = (i != j) & (np.abs(v) >= theta * np.sqrt(d[i] * d[j]))
    S = sps.csr_array((np.ones(s.sum(), dtype=np.int8), (i[s], j[s])), shape=A.shape)
    S = ((S + S.T) > 0).astype(np.int8).tocsr()
    S.sort_indices()
    return S


def _aggregate_python(S):
    """The greedy three-phase aggregation of SmoothedAggregationAMG.m (0-based labels)."""
    n = S.shape[0]
    ptr, ind = S.indptr, S.indices
    agg = np.full(n, -1, dtype=np.int64)
    k = 0
    for c in range(n):
        if agg[c] < 0:
            N = ind[ptr[c]:ptr[c + 1]]
            if np.all(agg[N] < 0):
                agg[c] = k
                agg[N] = k
                k += 1
    agg1 = agg.copy()
    for c in np.flatnonzero(agg < 0):
        a = agg1[ind[ptr[c]:ptr[c + 1]]]
        a = a[a >= 0]
        if a.size:
            agg[c] = a[0]
    for c in np.flatnonzero(agg < 0):
        if agg[c] < 0:
            N = ind[ptr[c]:ptr[c + 1]]
            N = N[agg[N] < 0]
            agg[c] = k
            agg[N] = k
            k += 1
    return agg


def aggregate(A, theta):
    """Aggregate labels (0-based) of the strength graph of ``A``.

    Uses PyAMG's ``standard_aggregation`` (the same three-phase greedy
    algorithm, in C++) when available.  PyAMG leaves isolated nodes
    unaggregated; they get their own aggregates appended at the end
    (MATLAB numbers them in phase 1, so only then the numbering differs).
    """
    S = strength(A, theta)
    try:
        from pyamg.aggregation.aggregate import standard_aggregation
    except ImportError:
        return _aggregate_python(S)
    AggOp, _ = standard_aggregation(S)
    AggOp = sps.csr_array(AggOp)
    counts = np.diff(AggOp.indptr)
    agg = np.full(S.shape[0], -1, dtype=np.int64)
    agg[counts > 0] = AggOp.indices
    lonely = np.flatnonzero(counts == 0)
    agg[lonely] = AggOp.shape[1] + np.arange(lonely.size)
    return agg


def spectral_radius(A, d, rng, its=15):
    """Power iteration for rho(D^-1 A)."""
    x = rng.random(A.shape[0])
    rho = 1.0
    for _ in range(its):
        y = (A @ x) / d
        rho = np.linalg.norm(y) / np.linalg.norm(x)
        x = y / np.linalg.norm(y)
    return rho


class SmoothedAggregationAMG:
    """Algebraic multigrid for symmetric positive definite (Laplace / mass type) matrices.

    ``amg = SmoothedAggregationAMG(A, theta=0.08, max_coarse=2000)``;
    ``x = amg.apply(b)`` is one V-cycle (``b`` may have several columns).

    Smoothed aggregation (Vanek, Mandel, Brezina): strength of connection
    ``|a_ij| >= theta sqrt(a_ii a_jj)``, greedy aggregation, piecewise
    constant tentative prolongation smoothed by one damped Jacobi step,
    Galerkin coarse matrices.  The V-cycle uses a forward Gauss-Seidel sweep
    before and a backward sweep after the coarse correction, so it is a
    symmetric preconditioner (for CG).  The coarsest level is factorised.

    Memory: per level only the lower triangle and the diagonal are kept
    (:class:`~ofempy.linalg.SymmetricTril`) plus the prolongation.

    The power iteration for the Jacobi damping uses a seeded generator
    (``seed``), so the hierarchy is reproducible (MATLAB used ``rand``).
    """

    def __init__(self, A, theta=0.08, max_coarse=2000, max_levels=15, seed=0):
        self.theta, self.max_coarse, self.max_levels = theta, max_coarse, max_levels
        rng = np.random.default_rng(seed)
        A = symmetrize(sps.csr_array(A))
        self.levels = []  # (SymmetricTril, P)
        for k in range(1, max_levels + 1):
            n = A.shape[0]
            if n <= max_coarse or k == max_levels:
                break
            agg = aggregate(A, theta)
            nc = int(agg.max()) + 1 if agg.size else 0
            if nc >= n or nc == 0:
                break  # no coarsening possible
            tril = SymmetricTril(A)
            d = A.diagonal()
            cnt = np.bincount(agg, minlength=nc)
            T = sps.csr_array((1 / np.sqrt(cnt[agg]), (np.arange(n), agg)), shape=(n, nc))
            omega = 4 / (3 * spectral_radius(A, d, rng))
            P = (T - omega * (sps.diags_array(1 / d) @ (A @ T))).tocsr()
            self.levels.append((tril, P))
            A = symmetrize(P.T @ A @ P)
        self._nnz = [t.nnz for t, _ in self.levels] + [A.nnz]
        self.coarse = spd_factor(A)
        self.coarse_size = A.shape[0]

    def apply(self, b):
        return self._vcycle(0, np.asarray(b))

    __call__ = apply

    def complexity(self):
        """Operator complexity ``sum(nnz(A_k)) / nnz(A_1)``."""
        return sum(self._nnz) / self._nnz[0]

    def aslinearoperator(self):
        from scipy.sparse.linalg import LinearOperator

        n = self.levels[0][0].shape[0] if self.levels else self.coarse_size
        return LinearOperator((n, n), matvec=self.apply, dtype=float)

    def _vcycle(self, k, b):
        if k == len(self.levels):
            return self.coarse.solve(b)
        tril, P = self.levels[k]
        x = tril.forward(b)  # forward Gauss-Seidel
        x = x + P @ self._vcycle(k + 1, P.T @ (b - tril.matvec(x)))
        x = x + tril.backward(b - tril.matvec(x))  # backward Gauss-Seidel
        return x
