"""Sparse linear algebra helpers for the solvers and preconditioners."""

from __future__ import annotations

import warnings
from contextlib import contextmanager

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

__all__ = ["DIRECT_BLAS_THREADS", "KRYLOV_BLAS_THREADS", "SymmetricGaussSeidel", "blas_threads", "direct_threads",
           "drop_zero_columns", "ilu_factor", "is_symmetric", "krylov_threads", "real_matvec", "spd_factor",
           "symmetrize"]

#: BLAS threads in the Krylov loops that ofempy runs itself (the CG of
#: ``solve`` / ``parabolic_solve`` with ``method="cg"``,
#: ``AdditiveJacobi.gradient_solve``, the P1 projections of ``tools`` and
#: ``lobpcg_mod_proj``); ``None`` leaves the BLAS libraries alone
KRYLOV_BLAS_THREADS = 1

#: OpenBLAS threads in the SuperLU solves of ``solve`` / ``parabolic_solve``
#: with ``method="direct"`` and of the normal-trace boundary projection.
#: SuperLU makes many small BLAS calls; for complex systems OpenBLAS wakes
#: its whole pool for each, so threads only cost time (3D H(curl) degree 2,
#: n = 12k, Ryzen 9950X: 1.9 s on 1 thread, 42.7 s on 32).  Real systems
#: take the same time on 1 and 32 threads (H1 degree 2, n = 55k: 24 s).
#: Other BLAS libraries are left alone: AOCL-BLAS takes about the same time
#: on 1 to 32 threads for both.  ``None`` leaves OpenBLAS alone too
DIRECT_BLAS_THREADS = 1

_THREADPOOLS = None  # threadpoolctl controller, created on first use


@contextmanager
def blas_threads(limit=1, internal_api=None):
    """Limit the threads of the BLAS libraries (OpenBLAS, MKL, ...) inside the ``with`` block.

    Krylov solvers spend their time in sparse products (single threaded) and
    in BLAS vector operations (memory bound, nothing to gain from threads).
    OpenBLAS starts one thread per core, and after every call its idle
    threads keep spinning, competing with the sparse kernels for memory
    bandwidth.  On 32 cores one BLAS thread saved 10-35 % of the time of CG
    with AMG or Hiptmair-Xu and 20-40 % of LOBPCG.  ofempy limits its own
    Krylov loops (see ``KRYLOV_BLAS_THREADS``) and SuperLU solves (see
    ``DIRECT_BLAS_THREADS``); wrap your own solver calls::

        with blas_threads():
            x, info = spla.bicgstab(A, b, M=hx.aslinearoperator())

    Limiting inside a preconditioner would not help: the spinning comes
    from the solver's own BLAS calls.  ``limit=None`` does not limit.
    ``internal_api`` (e.g. ``"openblas"``, as threadpoolctl names it) limits
    only that BLAS library.  Uses threadpoolctl: the limit holds for the
    whole process while the block runs, for the BLAS libraries loaded at the
    first call.
    """
    if limit is None:
        yield
        return
    global _THREADPOOLS
    if _THREADPOOLS is None:
        from threadpoolctl import ThreadpoolController

        _THREADPOOLS = ThreadpoolController()
    pools = _THREADPOOLS.select(user_api="blas")
    if internal_api is not None:
        pools = pools.select(internal_api=internal_api)
    with pools.limit(limits=limit):
        yield


def krylov_threads():
    """``blas_threads(KRYLOV_BLAS_THREADS)``: the limit of ofempy's own Krylov loops."""
    return blas_threads(KRYLOV_BLAS_THREADS)


def direct_threads():
    """``blas_threads(DIRECT_BLAS_THREADS, "openblas")``: the limit of ofempy's own SuperLU solves."""
    return blas_threads(DIRECT_BLAS_THREADS, "openblas")


def symmetrize(A):
    return ((A + A.T) / 2).tocsr()


def is_symmetric(A, rtol=0.0):
    """``A == A^T``, up to ``rtol * max|A|`` (assembled matrices are symmetric up to rounding)."""
    D = A - A.T
    return D.nnz == 0 or abs(D).max() <= rtol * abs(A).max()


def real_matvec(A, x):
    """``A @ x``; a real ``A`` times a complex ``x`` by real and imaginary part.

    SciPy multiplies a real sparse matrix with a complex vector by
    converting the matrix data to complex in every call; two real products
    are about twice as fast.
    """
    x = np.asarray(x)
    if not np.iscomplexobj(x) or np.issubdtype(A.dtype, np.complexfloating):
        return A @ x
    re, im = A @ x.real, A @ x.imag
    y = np.empty(re.shape, dtype=np.result_type(re.dtype, np.complex64))
    y.real, y.imag = re, im
    return y


def _superlu_gstrs():
    """SuperLU's triangular solve behind ``spsolve_triangular`` (private SciPy API), or None.

    Called directly it solves with the stored factor as is: no
    ``setdiag``, format check, matrix copy or eye matrix per call (twice as
    fast), and the transposed solve reuses the same arrays.  Checked on a
    small system; any change of the private interface falls back to
    ``spsolve_triangular``.
    """
    try:
        from scipy.sparse.linalg._dsolve._superlu import gstrs

        L = sps.csc_array(np.array([[1.0, 0.0], [0.5, 1.0]]))
        empty = (np.zeros(0), np.zeros(0, np.intc), np.zeros(3, np.intc))
        x, info = gstrs("T", 2, L.nnz, L.data, L.indices.astype(np.intc), L.indptr.astype(np.intc), 2, 0, *empty,
                        np.array([1.0, 1.0]))
        if info == 0 and np.allclose(x, [0.5, 1.0]):
            return gstrs
    except Exception:  # noqa: BLE001 - any failure means: use the public function
        pass
    return None


_GSTRS = _superlu_gstrs()


class SymmetricGaussSeidel:
    """Gauss-Seidel sweeps with a real symmetric matrix ``A``.

    With ``L = tril(A)`` and ``U = triu(A) = L^T``:

    * ``forward(b)``     = ``L^-1 b``  (forward sweep from x = 0)
    * ``forward(b, x)``  = ``x + L^-1 (b - A x)``  (forward sweep from x)
    * ``backward(b)``    = ``U^-1 b``  (backward sweep from x = 0)
    * ``backward(b, x)`` = ``x + U^-1 (b - A x)``
    * ``matvec(x)``      = ``A x``

    ``storage``:

    * ``"tril"`` (default): only ``L`` with a unit diagonal (CSC) and
      ``diag(A)`` are kept, half the memory of ``A``.  Both triangular
      solves use these arrays (SuperLU's sparse triangular solve, the one
      for ``U`` transposed); a sweep from ``x`` adds a product with ``A``.
    * ``"full"``: ``A`` in CSR (not copied if it is a canonical float64 CSR
      matrix already, e.g. the matrix of the Krylov solver), swept with
      PyAMG's compiled Gauss-Seidel kernel: one pass over the rows per
      sweep, about twice as fast as ``"tril"``.

    ``b`` / ``x`` may have several columns and be complex (real and
    imaginary parts are solved separately, the matrix stays real).
    """

    def __init__(self, A, storage="tril"):
        if storage not in ("tril", "full"):
            raise ValueError("storage must be 'tril' or 'full'")
        A = sps.csr_array(A)
        if np.issubdtype(A.dtype, np.complexfloating):
            raise ValueError("SymmetricGaussSeidel needs a real matrix")
        if A.dtype != np.float64:
            A = A.astype(np.float64)
        A.sum_duplicates()  # one entry per position (the kernel reads the diagonal once)
        self.d = A.diagonal()
        if np.any(self.d == 0):
            raise np.linalg.LinAlgError("zero on the diagonal")
        self.shape = A.shape
        self.storage = storage
        if storage == "full":
            from pyamg import amg_core

            self.A = A
            self._kernel = amg_core.gauss_seidel
        else:
            self.Lu = sps.csc_array(sps.tril(A, format="csc") @ sps.diags_array(1 / self.d))
            self.Lu.sort_indices()
            n = self.shape[0]
            self._L = (n, self.Lu.nnz, self.Lu.data, self.Lu.indices.astype(np.intc, copy=False),
                       self.Lu.indptr.astype(np.intc, copy=False))
            self._U = (n, 0, np.zeros(0), np.zeros(0, np.intc), np.zeros(n + 1, np.intc))  # unit upper factor

    @property
    def nnz(self):
        """nnz of the symmetric matrix."""
        return self.A.nnz if self.storage == "full" else 2 * self.Lu.nnz - self.shape[0]

    def _diag(self, b):
        return self.d if b.ndim == 1 else self.d[:, None]

    def matvec(self, x):
        if self.storage == "full":
            return real_matvec(self.A, x)
        x = np.asarray(x)
        d = self._diag(x)
        return real_matvec(self.Lu, d * x) + d * real_matvec(self.Lu.T, x) - d * x

    def forward(self, b, x=None):
        if self.storage == "full":
            return self._sweep(b, x, (0, self.shape[0], 1))
        b = np.asarray(b)
        if x is None:
            return self._by_parts(lambda r: self._tri("N", r) / self._diag(r), b)
        return x + self.forward(b - self.matvec(x))

    def backward(self, b, x=None):
        if self.storage == "full":
            return self._sweep(b, x, (self.shape[0] - 1, -1, -1))
        b = np.asarray(b)
        if x is None:
            return self._by_parts(lambda r: self._tri("T", r / self._diag(r)), b)
        return x + self.backward(b - self.matvec(x))

    # ------------------------------------------------------------ tril
    @staticmethod
    def _by_parts(f, b):
        """``f(b)`` for real ``f``, complex ``b`` by real and imaginary part."""
        if np.iscomplexobj(b):
            return f(np.ascontiguousarray(b.real)) + 1j * f(np.ascontiguousarray(b.imag))
        return f(b.astype(np.float64, copy=False))

    def _tri(self, trans, b):
        """``Lu^-1 b`` (trans 'N') or ``Lu^-T b`` ('T') for real ``b``."""
        if _GSTRS is not None:
            x, info = _GSTRS(trans, *self._L, *self._U, b)
            if info:
                raise np.linalg.LinAlgError("singular triangular factor")
            return np.ascontiguousarray(x)
        if trans == "N":  # setdiag(1) on the unit diagonal is harmless: no copy
            return spla.spsolve_triangular(self.Lu, b, lower=True, unit_diagonal=True, overwrite_A=True)
        # the upper solve zeroes the diagonal of the matrix it is given: copy
        return spla.spsolve_triangular(self.Lu.T, b, lower=False, unit_diagonal=True)

    # ------------------------------------------------------------ full
    def _run(self, x, b, rows):
        """One sweep on the real vector ``x`` in place (the kernel needs contiguous float64)."""
        x = np.ascontiguousarray(x, dtype=np.float64)
        self._kernel(self.A.indptr, self.A.indices, self.A.data, x, np.ascontiguousarray(b, dtype=np.float64),
                     *rows)
        return x

    def _sweep(self, b, x, rows):
        b = np.asarray(b)
        cplx = np.iscomplexobj(b) or (x is not None and np.iscomplexobj(x))
        if b.ndim == 1 and not cplx:
            return self._run(np.zeros(b.size) if x is None else np.array(x, dtype=np.float64), b, rows)
        n = self.shape[0]
        B = b.reshape(n, -1)
        X = np.zeros(B.shape, dtype=complex if cplx else float) if x is None else \
            np.asarray(x).reshape(B.shape).astype(complex if cplx else float)
        for c in range(B.shape[1]):
            if cplx:
                X[:, c] = self._run(X[:, c].real, B[:, c].real, rows) + 1j * self._run(X[:, c].imag, B[:, c].imag,
                                                                                         rows)
            else:
                X[:, c] = self._run(X[:, c], B[:, c], rows)
        return X.reshape(b.shape)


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
