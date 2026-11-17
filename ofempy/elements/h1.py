"""Hierarchical H1 elements (integrated Legendre), port of elements/H1Element.m."""

from __future__ import annotations

import numpy as np
import sympy as sp

from ..assembly import geometry_factor, ref_tensor_matrices, to_sparse, to_vector
from ..legendre import LegPoly, t, x
from ..quadrature import gauss_simplex
from .base import tabulate

__all__ = ["H1Element"]

u, v, w = sp.symbols("u v w")


class H1Element:
    """H1 conforming hierarchical element of polynomial degree ``degree``.

    Basis order per element: vertices, edges, faces (3D), interior, as in
    H1Element.m.  Edge functions are ordered polynomial degree first, then
    edge; face functions face first, then degree.

    There are two variants of the basis (``refTet`` 0 and 1).  They differ
    in 3D only, where variant 1 swaps the roles of local vertices 1 and 2
    for edges and faces; in 1D and 2D both variants are identical.
    """

    shape_function = "H1"

    def __init__(self, dim: int, degree: int):
        if dim not in (1, 2, 3):
            raise ValueError("dim must be 1, 2 or 3")
        if degree < 1:
            raise ValueError("degree must be >= 1")
        self.dim = dim
        self.degree = degree
        # exact for constant materials on affine elements
        self.degreeMass = 2 * degree
        self.degreeStiff = max(2 * degree - 2, 0)
        p = degree
        self.nodeDOFs = 1
        self.edgeDOFs = p - 1
        self.faceDOFs = (p - 1) * (p - 2) // 2 if dim == 3 else 0
        if dim == 2:
            self.interiorDOFs = (p - 1) * (p - 2) // 2
        elif dim == 3:
            self.interiorDOFs = (p - 1) * (p - 2) * (p - 3) // 6
        else:
            self.interiorDOFs = 0
        n_ed, n_fa = {1: (1, 0), 2: (3, 0), 3: (6, 4)}[dim]
        self.DOFsPerElement = (
            (dim + 1) * self.nodeDOFs + n_ed * self.edgeDOFs + n_fa * self.faceDOFs + self.interiorDOFs
        )
        self.vars = (u, v, w)[:dim]
        self.phi_sym = None  # [variant] -> list of Ns sympy expressions
        self.dphi_sym = None  # [variant] -> dim x Ns sympy Matrix
        self._phi = None
        self._dphi = None

    # ------------------------------------------------------------- basis
    def compute_basis(self):
        leg = LegPoly().compute_polynomials(self.degree + 2)
        p = self.degree

        def edge(i, a, b):
            # legIntS(i+2) in MATLAB, x = a - b, t = a + b
            return leg.legIntS[i + 1].subs({x: a - b, t: a + b}, simultaneous=True)

        if self.dim == 1:
            N = [1 - u, u]
            E = [edge(i, N[1], N[0]) for i in range(p - 1)]
            variants = [N + E]
        elif self.dim == 2:
            N = [1 - u - v, u, v]
            ke = [(0, 1), (0, 2), (1, 2)]
            E = [edge(i, N[b], N[a]) for i in range(p - 1) for a, b in ke]
            I = []
            for i in range(p - 2):
                for j in range(p - 2 - i):
                    q = N[2] * leg.leg[j].subs(x, 2 * N[2] - 1)
                    I.append(edge(i, N[1], N[0]) * q)
            variants = [N + E + I]
        else:
            N = [1 - u - v - w, u, v, w]
            ke = ([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],
                  [(0, 1), (0, 2), (0, 3), (2, 1), (1, 3), (2, 3)])
            kf = ([(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)],
                  [(0, 2, 1), (0, 1, 3), (0, 2, 3), (2, 1, 3)])

            def face(i, j, a, b, c):
                s = N[a] + N[b] + N[c]
                m = edge(i, N[a], N[b]) * N[c]
                n = leg.legS[j].subs({x: 2 * N[c] - s, t: s}, simultaneous=True)
                return m * n

            I = []
            for i in range(p - 3):
                for j in range(p - 3 - i):
                    for k in range(p - 3 - i - j):
                        m = edge(i, N[0], N[1]) * N[2]
                        n = leg.legS[j].subs({x: 2 * N[2] - (1 - N[3]), t: 1 - N[3]},
                                             simultaneous=True) * N[3]
                        I.append(m * n * leg.leg[k].subs(x, 2 * N[3] - 1))
            variants = []
            for r in range(2):
                E = [edge(i, N[a], N[b]) for i in range(p - 1) for a, b in ke[r]]
                F = [face(i, j, a, b, c)
                     for a, b, c in kf[r] for i in range(p - 2) for j in range(p - 2 - i)]
                variants.append(N + E + F + I)

        variants = [[sp.expand(f) for f in var] for var in variants]
        if len(variants) == 1:
            variants = variants * 2
        assert all(len(var) == self.DOFsPerElement for var in variants)
        self.phi_sym = variants
        self.dphi_sym = [sp.Matrix([[sp.diff(f, xi) for f in var] for xi in self.vars]) for var in variants]
        self._phi = [sp.lambdify(self.vars, [list(var)], "numpy") for var in variants]
        self._dphi = [sp.lambdify(self.vars, d.tolist(), "numpy") for d in self.dphi_sym]
        return self

    def _check(self):
        if self._phi is None:
            self.compute_basis()

    def phi(self, l):
        """Basis values at reference points ``l`` (Nq, dim): shape (2, Nq, 1, Ns)."""
        self._check()
        return np.stack([tabulate(f, l) for f in self._phi])

    def dphi(self, l):
        """Reference gradients at ``l`` (Nq, dim): shape (2, Nq, dim, Ns)."""
        self._check()
        return np.stack([tabulate(f, l) for f in self._dphi])

    # ---------------------------------------------------------- assembly
    def assemble_stiffness(self, phys, pIdx, mat):
        """``S_ij = int mat grad(phi_j) . grad(phi_i)`` over the elements ``pIdx``."""
        g = phys.geometry
        w, l = gauss_simplex(self.dim, self.degreeStiff)
        refTet, dofs, absdet = g.refTet[pIdx], phys.DOFs.el2DOF[pIdx], np.abs(g.detD[pIdx])
        DinvT = g.DinvT[pIdx]
        B = self.dphi(l)
        if callable(mat):
            elco = g.co[g.el[pIdx]]
            S = 0
            for q in range(w.size):
                d = np.matmul(DinvT, B[refTet, q])
                S = S + w[q] * np.matmul(d.swapaxes(1, 2), material_times(mat(points(elco, l[q])), d))
            S = S * absdet[:, None, None]
        else:
            S = ref_tensor_matrices(B, w, refTet, geometry_factor(DinvT, mat, absdet))
        return to_sparse(S, dofs, phys.DOFs.Nd)

    def assemble_mass(self, phys, pIdx, mat):
        """``M_ij = int mat phi_j phi_i`` over the elements ``pIdx``."""
        g = phys.geometry
        w, l = gauss_simplex(self.dim, self.degreeMass)
        refTet, dofs, absdet = g.refTet[pIdx], phys.DOFs.el2DOF[pIdx], np.abs(g.detD[pIdx])
        B = self.phi(l)
        if callable(mat):
            elco = g.co[g.el[pIdx]]
            M = 0
            for q in range(w.size):
                p = B[refTet, q]
                M = M + w[q] * np.matmul(p.swapaxes(1, 2), material_times(mat(points(elco, l[q])), p))
            M = M * absdet[:, None, None]
        else:
            M = ref_tensor_matrices(B, w, refTet, geometry_factor(None, mat, absdet))
        return to_sparse(M, dofs, phys.DOFs.Nd)

    def assemble_damping(self, phys, pIdx, mat):
        return None

    def volume_force(self, phys, value, pIdx):
        """``b_i = int value phi_i`` over the elements ``pIdx``."""
        g = phys.geometry
        w, l = gauss_simplex(self.dim, self.degreeMass)
        refTet, dofs, absdet = g.refTet[pIdx], phys.DOFs.el2DOF[pIdx], np.abs(g.detD[pIdx])
        P = self.phi(l)[:, :, 0, :]  # (2, Nq, Ns)
        if callable(value):
            elco = g.co[g.el[pIdx]]
            F = 0
            for q in range(w.size):
                F = F + w[q] * P[refTet, q] * np.asarray(value(points(elco, l[q])), dtype=float).reshape(-1, 1)
        else:
            Pw = np.einsum("q,vqi->vi", w, P)[refTet]
            val = np.asarray(value)
            F = Pw * (val.reshape(-1, 1) if val.ndim else val)
        return to_vector(F * absdet[:, None], dofs, phys.DOFs.Nd)


def points(elco, lq):
    """Physical points (Ne, dim) of the reference point ``lq`` (dim,)."""
    bary = np.concatenate([[1 - lq.sum()], lq])
    return np.einsum("k,ekd->ed", bary, elco)


def material_times(A, P):
    """Material values ``A`` (scalar, (Ne,), (d,d) or (Ne,d,d)) times basis values ``P`` (Ne, d, Ns)."""
    A = np.asarray(A)
    if A.ndim == 0:
        return A * P
    if A.ndim == 1 or A.shape[1:] == (1, 1):
        return A.reshape(-1, 1, 1) * P
    return np.matmul(A, P)
