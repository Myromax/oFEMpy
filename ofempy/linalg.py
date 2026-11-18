"""Sparse linear algebra helpers for the solvers and preconditioners."""

from __future__ import annotations

import warnings

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

__all__ = ["SymmetricTril", "drop_zero_columns", "ilu_factor", "is_symmetric", "spd_factor", "symmetrize"]


def symmetrize(A):
    return ((A + A.T) / 2).tocsr()


def is_symmetric(A):
    D = A - A.T
    return D.nnz == 0 or abs(D).max() == 0


class SymmetricTril:
    """A symmetric matrix stored by its lower triangle only.

    ``L = tril(A)`` is kept as ``Lu = L D^-1`` (unit diagonal, CSC) plus the
    diagonal ``d``, so both triangular solves run without copying the
    matrix (``spsolve_triangular`` with ``unit_diagonal`` and
    ``overwrite_A``; the transposed solve reuses the CSC arrays):

    * ``forward(b)``  = ``L^-1 b``    (forward Gauss-Seidel sweep from 0)
    * ``backward(b)`` = ``L^-T b``    (backward sweep)
    * ``matvec(x)``   = ``A x = L x + L^T x - d x``

    ``b`` / ``x`` may have several columns and be complex.
    """

    def __init__(self, A):
        A = sps.csr_array(A)
        self.d = A.diagonal()
        if np.any(self.d == 0):
            raise np.linalg.LinAlgError("zero on the diagonal")
        Lu = sps.tril(A, format="csc") @ sps.diags_array(1 / self.d)
        self.Lu = sps.csc_array(Lu)
        self.Lu.sort_indices()
        self.shape = A.shape

    @property
    def nnz(self):
        """nnz of the full symmetric matrix."""
        return 2 * self.Lu.nnz - self.shape[0]

    def _d(self, b):
        return self.d if b.ndim == 1 else self.d[:, None]

    def forward(self, b):
        y = spla.spsolve_triangular(self.Lu, b, lower=True, unit_diagonal=True, overwrite_A=True)
        return y / self._d(b)

    def backward(self, b):
        return spla.spsolve_triangular(self.Lu.T, b / self._d(b), lower=False, unit_diagonal=True,
                                       overwrite_A=True)

    def matvec(self, x):
        d = self._d(x)
        return self.Lu @ (d * x) + d * (self.Lu.T @ x) - d * x


class _Solve:
    """Wraps a solve function; complex right hand sides with a real
    factorisation are solved by real and imaginary part."""

    def __init__(self, fun, kind, real):
        self._fun = fun
        self.kind = kind
        self.real = real

    def solve(self, b):
        b = np.asarray(b)
        if self.real and np.iscomplexobj(b):
            return self._fun(np.ascontiguousarray(b.real)) + 1j * self._fun(np.ascontiguousarray(b.imag))
        return self._fun(b)

    __call__ = solve


def spd_factor(A):
    """Factorisation of a symmetric positive definite matrix; ``.solve(b)``.

    Uses CHOLMOD (scikit-sparse) when installed, else SuperLU with COLAMD
    ordering (SciPy has no sparse Cholesky).
    """
    A = sps.csc_array(A)
    try:
        from sksparse.cholmod import cholesky  # type: ignore

        f = cholesky(A)
        return _Solve(f, "cholmod", np.isrealobj(A.data))
    except ImportError:
        pass
    except Exception:  # not positive definite: fall back to LU
        pass
    # COLAMD (SuperLU's default) gives far less fill than MMD_AT_PLUS_A on
    # 3D FEM matrices (H(curl) degree 2: 4x less fill, 15x faster)
    lu = spla.splu(A, permc_spec="COLAMD")
    return _Solve(lu.solve, "superlu", np.isrealobj(A.data))


def ilu_factor(A, drop_tol=1e-3, fill_factor=10.0):
    """Threshold incomplete factorisation as a stand-in for MATLAB's ``ichol(...,'ict')``.

    SciPy has no incomplete Cholesky; ``spilu`` (ILUT) is used instead.  It
    is only approximately symmetric, which is fine as a preconditioner for
    Krylov methods on symmetric problems in practice.  ``.solve(b)``
    applies the factorisation once.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", sps.SparseEfficiencyWarning)
        f = spla.spilu(sps.csc_array(A), drop_tol=drop_tol, fill_factor=fill_factor)

    def solve(b):
        if b.ndim == 1:
            return f.solve(b)
        return np.column_stack([f.solve(b[:, k]) for k in range(b.shape[1])])

    return _Solve(solve, "ilu", np.isrealobj(A.data))


def drop_zero_columns(P, tol=1e-8):
    """Drop (numerically) zero columns, they make auxiliary matrices singular.

    Columns with a norm below ``tol`` times the largest come from round-off
    (e.g. edges nearly perpendicular to an axis in Pi); genuine columns are
    > 1e-6 relative.
    """
    P = sps.csc_array(P)
    n = np.sqrt(np.asarray(P.multiply(P).sum(axis=0)).ravel())
    if n.size == 0 or n.max() == 0:
        return P[:, :0]
    return P[:, np.flatnonzero(n > tol * n.max())]
