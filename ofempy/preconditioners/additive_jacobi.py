"""Two-level additive preconditioner for H(curl), port of preconditioners/AdditiveJacobi.m."""

from __future__ import annotations

import warnings

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla
from scipy.sparse.linalg import LinearOperator

from ..linalg import ilu_factor, krylov_threads, real_matvec, spd_factor, symmetrize
from .amg import SmoothedAggregationAMG

__all__ = ["AdditiveJacobi", "extract_blocks"]


def extract_blocks(C, E, nd):
    """``B[e] = C[E[e]][:, E[e]]`` for all elements at once (Ne, Ns, Ns).

    Every entry is found by binary search in the sorted keys of the
    nonzeros (like extractBlocks in AdditiveJacobi.m), one local row at a
    time to bound the temporary memory.
    """
    C = sps.csr_array(C)
    C.sum_duplicates()
    C.sort_indices()
    r = np.repeat(np.arange(C.shape[0], dtype=np.int64), np.diff(C.indptr))
    keys = r * nd + C.indices  # increasing in CSR order
    ne, ns = E.shape
    E = E.astype(np.int64)
    B = np.zeros((ne, ns, ns), dtype=C.dtype)
    for i in range(ns):
        q = E[:, i, None] * nd + E  # (Ne, Ns): row E[e,i], columns E[e,:]
        loc = np.searchsorted(keys, q)
        loc = np.minimum(loc, keys.size - 1)
        hit = keys[loc] == q
        B[:, i, :] = np.where(hit, C.data[loc], 0)
    return B


class AdditiveJacobi:
    """``B = sum_K R_K^T (R_K A R_K^T)^-1 R_K + G L^-1 G^T`` for H(curl) problems.

    The first part inverts the blocks of ``A`` on the DOFs of every element
    (overlapping block Jacobi), the second part corrects on the gradient
    space with the discrete gradient ``G`` and ``L = G^T A G``.

    Single matrix::

        p = AdditiveJacobi(dofs, A)
        p.nodal_solve(G, G.T @ A @ G, free, ams_dofs)
        y = p.preconditioner(r)

    Frequency sweep for ``A = S + 1j omega M`` (eddy currents): the blocks of
    S and M are extracted once; ``G^T S G = 0``, so ``L = 1j omega G^T M G``
    is factorised once for all frequencies::

        p = AdditiveJacobi(dofs, S, M)
        p.gradient_correction(G, M, free, ams_dofs, solver="ict")
        for omega in ...:
            p.set_frequency(omega)   # blocks of S + omega M, L scaled by 1/(1j omega)

    ``gradient_solve(rhs)`` solves ``L x = rhs`` accurately (factorisation,
    or CG with smoothed aggregation AMG, which is symmetric; MATLAB's PCG
    with ``ichol`` has no SciPy counterpart, and PCG with the non-symmetric
    ILU stagnates).  The preconditioner accepts blocks of right hand sides.
    ``solver='ict'`` uses ILU (SciPy has no incomplete Cholesky); ``'amg'``
    is offered too, ``G^T M G`` being a discrete Laplacian.
    """

    def __init__(self, dofhandler, A, M=None):
        E = dofhandler.el2DOF
        ne, ns = E.shape
        nd = dofhandler.Nd
        self.sweep = M is not None
        C = A + 1j * M if self.sweep else A
        B = extract_blocks(C, E, nd)
        del C
        if self.sweep:
            self._Sb, self._Mb = B.real.copy(), B.imag.copy()
            B = None
        Eb = E.astype(np.int64)
        keys = (np.broadcast_to(Eb[:, :, None], (ne, ns, ns)) * nd
                + np.broadcast_to(Eb[:, None, :], (ne, ns, ns))).ravel()
        ukey, self._ic = np.unique(keys, return_inverse=True)
        ri, ci = ukey // nd, ukey % nd
        free = dofhandler.freeDOFs
        fmap = np.full(nd, -1, dtype=np.int64)
        fmap[free] = np.arange(free.size)
        self._keep = (fmap[ri] >= 0) & (fmap[ci] >= 0)
        self._rowF, self._colF = fmap[ri[self._keep]], fmap[ci[self._keep]]
        self._nkeys = ukey.size
        self.nf = free.size
        self.prec = None
        self.G = self.GT = None
        self._L = None
        self._Lmat = None
        self._L_cg = None  # symmetric preconditioner of the accurate gradient solve
        self.nodal_correct = False
        self.use_decomp = False
        self.grad_scale = 1.0
        if not self.sweep:
            self.prec = self._assemble_inverse(B)

    def _assemble_inverse(self, B):
        inv = np.linalg.inv(B).ravel()
        if np.iscomplexobj(inv):
            vals = (np.bincount(self._ic, weights=inv.real, minlength=self._nkeys)
                    + 1j * np.bincount(self._ic, weights=inv.imag, minlength=self._nkeys))
        else:
            vals = np.bincount(self._ic, weights=inv, minlength=self._nkeys)
        return sps.csr_array((vals[self._keep], (self._rowF, self._colF)), shape=(self.nf, self.nf))

    def set_frequency(self, omega):
        """Block part for ``S + omega M``, gradient part for ``S + 1j omega M``."""
        if not self.sweep:
            raise RuntimeError("set_frequency needs the constructor AdditiveJacobi(dofs, S, M)")
        self.prec = self._assemble_inverse(self._Sb + omega * self._Mb)
        self.grad_scale = 1 / (1j * omega)

    @staticmethod
    def _restrict(G, free, amsdofs):
        Gf = sps.csc_array(sps.csr_array(G)[free])[:, amsdofs]
        nz = np.flatnonzero(np.diff(Gf.indptr) > 0)  # zero columns make L singular
        return sps.csr_array(Gf[:, nz]), nz

    def nodal_solve(self, G, L, free, amsdofs):
        """Gradient correction with a given ``L = G^T A G`` (indexed by all gradient columns)."""
        self.nodal_correct = True
        self.G, nz = self._restrict(G, free, amsdofs)
        self.GT = self.G.T
        self._L_cg = None
        L = sps.csr_array(L)[amsdofs][:, amsdofs]
        self._Lmat = sps.csr_array(L[nz][:, nz])
        self.grad_scale = 1.0
        self._L = _factorise(self._Lmat)
        self.use_decomp = True

    def gradient_correction(self, G, M, free, amsdofs, solver="chol", drop_tol=1e-3):
        """Gradient correction for ``A = S + 1j omega M`` with ``G^T S G = 0``."""
        solver = solver.lower()
        self.nodal_correct = True
        self.G, _ = self._restrict(G, free, amsdofs)
        self.GT = self.G.T
        self._L_cg = None
        Mf = sps.csr_array(M)[free][:, free]
        self._Lmat = symmetrize(self.GT @ Mf @ self.G)
        if solver == "chol":
            self._L = _factorise(self._Lmat)
            self.use_decomp = True
        elif solver in ("ict", "ilu"):
            self._L = ilu_factor(self._Lmat, drop_tol)
            self.use_decomp = False
        elif solver == "amg":
            self._L = SmoothedAggregationAMG(self._Lmat)
            self.use_decomp = False
        else:
            raise ValueError("solver must be 'chol', 'ict' or 'amg'")

    def _apply_L(self, r):
        return self._L.solve(r) if hasattr(self._L, "solve") else self._L.apply(r)

    def gradient_solve(self, rhs, tol=1e-12):
        """Accurate solution of ``L x = rhs`` (times ``grad_scale``)."""
        rhs = np.asarray(rhs)
        if self.use_decomp:
            x = self._L.solve(rhs)
        else:
            if self._L_cg is None:
                amg = self._L if isinstance(self._L, SmoothedAggregationAMG) else SmoothedAggregationAMG(self._Lmat)
                self._L_cg = LinearOperator(self._Lmat.shape, matvec=amg.apply, dtype=self._Lmat.dtype)
            P = self._L_cg
            cols = rhs[:, None] if rhs.ndim == 1 else rhs
            out = []
            for k in range(cols.shape[1]):
                with krylov_threads():
                    xk, info = spla.cg(self._Lmat, cols[:, k], rtol=tol, maxiter=1000, M=P)
                if info != 0:
                    warnings.warn(f"cg for the gradient system did not converge (info {info})", stacklevel=2)
                out.append(xk)
            x = out[0] if rhs.ndim == 1 else np.column_stack(out)
        return self.grad_scale * x

    def preconditioner(self, r):
        if self.prec is None:
            raise RuntimeError("call set_frequency before using the preconditioner")
        r = np.asarray(r)
        y = real_matvec(self.prec, r)
        if self.nodal_correct:
            y = y + self.grad_scale * real_matvec(self.G, self._apply_L(real_matvec(self.GT, r)))
        return y

    apply = preconditioner
    __call__ = preconditioner

    def aslinearoperator(self, dtype=complex):
        return LinearOperator((self.nf, self.nf), matvec=self.preconditioner, dtype=dtype)


def _factorise(A):
    """Cholesky-type factorisation if Hermitian positive definite, LU otherwise."""
    A = sps.csc_array(A)
    try:
        return spd_factor(A)
    except RuntimeError:
        lu = spla.splu(A)
        from ..linalg import _Solve

        return _Solve(lu.solve, "superlu", np.isrealobj(A.data))
