"""Smoothed aggregation AMG, port of preconditioners/SmoothedAggregationAMG.m."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from ..linalg import SymmetricGaussSeidel, is_symmetric, spd_factor, symmetrize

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
    """The greedy three-phase aggregation of SmoothedAggregationAMG.m (0-based labels).

    Nodes without strong connections become one-node aggregates here, as in
    MATLAB; :func:`aggregate` leaves them unaggregated.
    """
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
    """Aggregate labels (0-based) of the strength graph of ``A``; -1 for isolated nodes.

    Uses PyAMG's ``standard_aggregation`` (the same three-phase greedy
    algorithm, in C++) when available.  Nodes without strong connections
    are not aggregated (label -1), as in PyAMG and the SA literature: they
    are left to the smoother.  MATLAB made each of them a one-node
    aggregate, which keeps the coarse grids of high order matrices large
    (H1 degree 4: operator complexity 4.2 instead of 1.3, setup 9x slower).
    The aggregates of the other nodes are those of the MATLAB algorithm.
    """
    S = strength(A, theta)
    isolated = np.diff(S.indptr) == 0
    try:
        from pyamg.aggregation.aggregate import standard_aggregation
    except ImportError:
        agg = _aggregate_python(S)
        agg[isolated] = -1
        used = np.unique(agg[~isolated])
        agg[~isolated] = np.searchsorted(used, agg[~isolated])
        return agg
    AggOp, _ = standard_aggregation(S)
    AggOp = sps.csr_array(AggOp)
    counts = np.diff(AggOp.indptr)
    agg = np.full(S.shape[0], -1, dtype=np.int64)
    agg[counts > 0] = AggOp.indices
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
    Run SciPy's solvers with it inside ``with ofempy.linalg.blas_threads():``.

    Smoothed aggregation (Vanek, Mandel, Brezina): strength of connection
    ``|a_ij| >= theta sqrt(a_ii a_jj)``, greedy aggregation (nodes without
    strong connections are left to the smoother, see :func:`aggregate`),
    piecewise constant tentative prolongation smoothed by one damped Jacobi
    step, Galerkin coarse matrices.  The V-cycle uses a forward Gauss-Seidel
    sweep before and a backward sweep after the coarse correction, so it is
    a symmetric preconditioner (for CG).  The coarsest level is factorised.
    Complex right hand sides are cycled by real and imaginary part.

    ``storage`` (see :class:`~ofempy.linalg.SymmetricGaussSeidel`):
    ``"tril"`` (default) keeps per level only ``tril(A)`` and ``diag(A)``
    plus the prolongation, as SmoothedAggregationAMG.m; ``"full"`` keeps
    the matrix of every level in CSR (the finest one is the given matrix,
    not a copy, if it is a float64 CSR matrix, symmetric up to rounding)
    and smooths with PyAMG's kernel: faster, and as the finest matrix is
    shared (e.g. with the Krylov solver), the hierarchy needs less memory
    than with ``"tril"`` (H1 degree 2: half).

    ``improve_candidates``: symmetric Gauss-Seidel sweeps on ``A B = 0`` that
    smooth the near null space candidate ``B`` (the constants) on every
    level before the tentative prolongation interpolates it (as PyAMG's
    ``improve_candidates``); the aggregate norms of ``B`` are the next
    level's candidate.  With coefficient jumps and higher degrees this
    matters (EQS example, H1 degree 2: 56 instead of 97 CG iterations, 4
    sweeps); P1 and the Hiptmair-Xu auxiliary problems are unchanged.  ``0``
    is SmoothedAggregationAMG.m: constants on every level.

    The power iteration for the Jacobi damping uses a seeded generator
    (``seed``), so the hierarchy is reproducible (MATLAB used ``rand``).
    """

    def __init__(self, A, theta=0.08, max_coarse=2000, max_levels=15, seed=0, storage="tril",
                 improve_candidates=4):
        self.theta, self.max_coarse, self.max_levels = theta, max_coarse, max_levels
        self.storage, self.improve_candidates = storage, improve_candidates
        rng = np.random.default_rng(seed)
        A = sps.csr_array(A)
        if not is_symmetric(A, rtol=1e-12):  # rounding (assembly): keep A, no copy
            A = symmetrize(A)
        self.levels = []  # (SymmetricGaussSeidel, P, P^T)
        B = np.ones(A.shape[0])  # near null space candidate (constants)
        for k in range(1, max_levels + 1):
            n = A.shape[0]
            if n <= max_coarse or k == max_levels:
                break
            agg = aggregate(A, theta)
            nc = int(agg.max()) + 1 if agg.size else 0
            if nc >= n or nc == 0:
                break  # no coarsening possible
            smoother = SymmetricGaussSeidel(A, storage)
            d = smoother.d
            rows = np.flatnonzero(agg >= 0)
            zero = np.zeros(n)
            for _ in range(improve_candidates):  # symmetric Gauss-Seidel on A B = 0
                B = smoother.backward(zero, smoother.forward(zero, B))
            # tentative prolongation: B restricted to each aggregate, normalised; the
            # aggregate norms are the candidate of the next level
            norms = np.sqrt(np.bincount(agg[rows], weights=B[rows] ** 2, minlength=nc))
            if np.any(norms == 0):  # degenerate aggregate: fall back to constants there
                bad = norms[agg[rows]] == 0
                B[rows[bad]] = 1.0
                norms = np.sqrt(np.bincount(agg[rows], weights=B[rows] ** 2, minlength=nc))
            T = sps.csr_array((B[rows] / norms[agg[rows]], (rows, agg[rows])), shape=(n, nc))
            # without improvement every level starts from constants again (SmoothedAggregationAMG.m)
            B = norms if improve_candidates else np.ones(nc)
            omega = 4 / (3 * spectral_radius(A, d, rng))
            P = (T - omega * (sps.diags_array(1 / d) @ (A @ T))).tocsr()
            # the CSC view P^T: an explicit CSR copy saves only 2-3 % of a V-cycle
            self.levels.append((smoother, P, P.T))
            A = symmetrize(P.T @ A @ P)
        self._nnz = [s.nnz for s, _, _ in self.levels] + [A.nnz]
        self.coarse_matrix = A  # at most max_coarse rows (for copies of the hierarchy, ofempy.gpu)
        self.coarse = spd_factor(A)
        self.coarse_size = A.shape[0]

    def apply(self, b):
        b = np.asarray(b)
        if np.iscomplexobj(b):  # all operators are real
            return self._vcycle(0, b.real) + 1j * self._vcycle(0, b.imag)
        return self._vcycle(0, b)

    __call__ = apply

    def complexity(self):
        """Operator complexity ``sum(nnz(A_k)) / nnz(A_1)``."""
        return sum(self._nnz) / self._nnz[0]

    def aslinearoperator(self):
        from scipy.sparse.linalg import LinearOperator

        n = self.levels[0][0].shape[0] if self.levels else self.coarse_size
        return LinearOperator((n, n), matvec=self.apply, matmat=self.apply, dtype=float)

    def _vcycle(self, k, b):
        if k == len(self.levels):
            return self.coarse.solve(b)
        smoother, P, R = self.levels[k]
        x = smoother.forward(b)  # forward Gauss-Seidel
        x = x + P @ self._vcycle(k + 1, R @ (b - smoother.matvec(x)))
        return smoother.backward(b, x)  # backward Gauss-Seidel
