"""Hiptmair-Xu auxiliary space preconditioner, port of preconditioners/HiptmairXu.m."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from scipy.sparse.linalg import LinearOperator

from ..linalg import SymmetricGaussSeidel, drop_zero_columns, ilu_factor, is_symmetric, spd_factor, symmetrize
from .amg import SmoothedAggregationAMG

__all__ = ["HiptmairXu"]


class HiptmairXu:
    """Auxiliary space preconditioner for H(curl) problems (Hiptmair & Xu 2007; like hypre's AMS).

    For ``A`` = curl-curl + mass (``S + M``, ``S + omega M``, ...)::

        B = smoother + G B_G G^T + sum_d Pi_d B_d Pi_d^T

    ``G`` is the discrete gradient (H1 -> H(curl)), ``B_G ~ (G^T A G)^-1``;
    ``Pi_d`` interpolates the d-th component of continuous piecewise linear
    vector fields into the Whitney DOFs, ``B_d ~ (Pi_d^T A Pi_d)^-1``.  The
    auxiliary problems are scalar H1 problems solved with smoothed
    aggregation AMG (default), a factorisation (``'chol'``) or ILU
    (``'ict'``/``'ilu'``; SciPy has no incomplete Cholesky).  With AMG the
    iteration count does not grow with the mesh.  Higher-order modes are
    handled by the smoother (symmetric Gauss-Seidel on A).

    ``hx = HiptmairXu(A, G, Pi)`` with everything on the free DOFs and
    ``Pi`` a list of the component blocks, or
    ``hx = HiptmairXu.from_problem(phys, A)`` (``A`` on all DOFs).
    ``hx.apply(r)`` applies the preconditioner (``r`` may be complex, e.g.
    for ``S + 1j omega M`` use the preconditioner of ``S + omega M``);
    ``hx.aslinearoperator()`` gives the ``M=`` argument of SciPy's solvers;
    run them inside ``with ofempy.linalg.blas_threads():`` (idle BLAS
    threads slow down the sparse kernels).

    ``cycle``: ``'multiplicative'`` (default, symmetric: smooth, G, Pi, G,
    smooth) or ``'additive'``.

    ``storage`` (smoother and auxiliary AMG, see
    :class:`~ofempy.linalg.SymmetricGaussSeidel`): ``"tril"`` (default, as
    HiptmairXu.m) keeps of the system matrix only ``tril(A)`` and
    ``diag(A)``; ``"full"`` keeps ``A`` in CSR (the given matrix, not a
    copy, if it is a float64 CSR matrix, symmetric up to rounding): the
    smoothing is twice as fast, a cycle about 20 % (``from_problem``
    restricts ``A`` to the free DOFs, a copy either way).  ``A`` must be
    real symmetric positive definite; complex residuals are preconditioned
    by real and imaginary part.
    """

    def __init__(self, A, G, Pi, cycle="multiplicative", aux_solver="amg", storage="tril"):
        cycle, aux_solver = cycle.lower(), aux_solver.lower()
        if cycle not in ("multiplicative", "additive"):
            raise ValueError("cycle must be 'multiplicative' or 'additive'")
        if aux_solver not in ("amg", "chol", "ict", "ilu"):
            raise ValueError("aux_solver must be 'amg', 'chol' or 'ict'")
        A = sps.csr_array(A)
        if np.iscomplexobj(A.data):
            raise ValueError("A has to be real (use e.g. S + omega*M for S + 1j*omega*M)")
        if not isinstance(Pi, (list, tuple)):
            Pi = [Pi]
        if not is_symmetric(A, rtol=1e-12):  # rounding (assembly): keep A, no copy
            A = symmetrize(A)
        self.cycle, self.aux_solver, self.storage = cycle, aux_solver, storage
        self.G = sps.csr_array(drop_zero_columns(G))
        self.Pi = [sps.csr_array(drop_zero_columns(P)) for P in Pi]
        # transposes as CSC views (explicit CSR copies cost 2/3 of A's memory for 0-10 % speed)
        self.GT = self.G.T
        self.PiT = [P.T for P in self.Pi]
        self.smoother = SymmetricGaussSeidel(A, storage)
        self.BG = self._auxiliary(A, self.G, self.GT)
        self.BPi = [self._auxiliary(A, P, PT) for P, PT in zip(self.Pi, self.PiT)]
        self.shape = A.shape

    # --------------------------------------------------------- set up
    @classmethod
    def from_problem(cls, phys, A, **kw):
        """Build G and Pi from the H(curl) problem ``phys``; ``A`` on all DOFs (e.g. ``S + M``).

        Everything is restricted to the free DOFs; the gradients are those of
        H1 functions vanishing on the Dirichlet boundary (else G^T A G is
        singular).
        """
        G, Pi = cls.auxiliary_matrices(phys)
        f = phys.DOFs.freeDOFs
        G = sps.csc_array(G[f])[:, phys.DOFs.ams_dofs(phys)]
        Pi = [P[f] for P in Pi]
        A = sps.csr_array(A)[f][:, f]
        return cls(A, G, Pi, **kw)

    @staticmethod
    def auxiliary_matrices(phys):
        """``G`` (all DOFs x ams columns) and ``Pi[d]`` (all DOFs x nodes).

        The Whitney DOF of a linear field u is the circulation along the
        edge, ``t_e . (u_a + u_b) / 2``; the H(curl) basis has the opposite
        sign of the textbook Whitney function, hence the factor -1.
        """
        fe, g = phys.element, phys.geometry
        G = fe.ams(phys)
        ed = g.ed.astype(np.int64)
        ne = ed.shape[0]
        t = g.co[ed[:, 1]] - g.co[ed[:, 0]]
        # components that are round-off (edges perpendicular to an axis)
        t[np.abs(t) < 1e-12 * np.linalg.norm(t, axis=1)[:, None]] = 0
        rows = np.concatenate([np.arange(ne), np.arange(ne)])
        cols = np.concatenate([ed[:, 0], ed[:, 1]])
        Pi = []
        for d in range(g.dim):
            vals = -np.concatenate([t[:, d], t[:, d]]) / 2
            Pi.append(sps.csr_array((vals, (rows, cols)), shape=(phys.DOFs.Nd, g.Nco)))
        return G, Pi

    def _auxiliary(self, A, P, PT):
        Ap = symmetrize(PT @ (A @ P))
        if self.aux_solver == "amg":
            return SmoothedAggregationAMG(Ap, storage=self.storage).apply
        if self.aux_solver == "chol":
            return spd_factor(Ap).solve
        return ilu_factor(Ap).solve

    # ----------------------------------------------------------- apply
    def _correct_G(self, r):
        return self.G @ self.BG(self.GT @ r)

    def _correct_Pi(self, r):
        x = 0
        for P, PT, B in zip(self.Pi, self.PiT, self.BPi):
            x = x + P @ B(PT @ r)
        return x

    def apply(self, r):
        r = np.asarray(r)
        if np.iscomplexobj(r):  # all operators are real
            return self._apply(r.real) + 1j * self._apply(r.imag)
        return self._apply(r)

    def _apply(self, r):
        T = self.smoother
        if self.cycle == "multiplicative":
            x = T.forward(r)  # forward Gauss-Seidel
            x = x + self._correct_G(r - T.matvec(x))
            x = x + self._correct_Pi(r - T.matvec(x))
            x = x + self._correct_G(r - T.matvec(x))
            return T.backward(r, x)  # backward Gauss-Seidel
        # symmetric Gauss-Seidel + both corrections
        d = T.d if r.ndim == 1 else T.d[:, None]
        return T.backward(d * T.forward(r)) + self._correct_G(r) + self._correct_Pi(r)

    preconditioner = apply
    __call__ = apply

    def aslinearoperator(self, dtype=float):
        return LinearOperator(self.shape, matvec=self.apply, matmat=self.apply, dtype=dtype)
