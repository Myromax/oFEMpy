"""Hierarchical H(div) elements, port of elements/HDivElement.m."""

from __future__ import annotations

import numpy as np
import sympy as sp

from ..assembly import geometry_factor, material_times, points, ref_tensor_matrices, to_sparse, to_vector
from ..legendre import LegPoly, t, x
from ..quadrature import gauss_simplex
from .hcurl import HCurlElement
from .base import cached_basis, physical_points, reference_values
from .vector import VectorBasis, cross, curl3, div, grad, u, v, w

__all__ = ["HDivElement"]


class HDivElement:
    """H(div) conforming element of degree ``degree`` >= 0 in 2D and 3D.

    2D: the HCurl basis rotated by ``R = [[0, 1], [-1, 0]]`` (edge DOFs),
    its divergence is the HCurl curl.  3D: face functions (face first) and
    interior functions as in HDivElement.m.  Maps (contravariant Piola):
    ``N = Dk N_ref / detD``, ``div N = div_ref / detD``.
    """

    shape_function = "HDiv"
    nodeDOFs = 0

    def __init__(self, dim: int, degree: int):
        if dim not in (2, 3):
            raise ValueError("HDivElement is implemented for dim = 2 and 3")
        if degree < 0:
            raise ValueError("degree must be >= 0")
        self.dim = dim
        self.degree = degree
        self.degreeMass = 2 * max(degree, 1)
        self.degreeStiff = 2 * max(degree - 1, 0)
        self.edgeDOFs = 0
        self.faceDOFs = 0
        self.interiorDOFs = 0
        self.DOFsPerElement = 0
        self.basis = None

    @cached_basis
    def compute_basis(self):
        p = self.degree
        if self.dim == 2:
            hc = HCurlElement(2, p).compute_basis()
            rot = lambda f: sp.Matrix([f[1], -f[0]])
            fields = [[rot(f) for f in fs] for fs in hc.basis.fields]
            ops = [[sp.Matrix([div(f, (u, v))]) for f in fs] for fs in fields]
            self.basis = VectorBasis((u, v), fields, ops)
            self.edgeDOFs, self.interiorDOFs = hc.edgeDOFs, hc.interiorDOFs
        else:
            V = (u, v, w)
            l = [1 - u - v - w, u, v, w]
            g = [grad(li, V) for li in l]
            leg = LegPoly().compute_polynomials(p + 2)
            uF = lambda i, a, b: leg.legIntS[i + 1].subs({x: l[a] - l[b], t: l[a] + l[b]}, simultaneous=True)
            vF = lambda j, a, b, c: l[c] * leg.legS[j].subs(
                {x: l[c] - l[a] - l[b], t: l[a] + l[b] + l[c]}, simultaneous=True)
            kf = ([(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)],
                  [(0, 2, 1), (0, 1, 3), (0, 2, 3), (2, 1, 3)])
            fields = []
            for r in range(2):
                F = []
                for a, b, c in kf[r]:
                    F.append(l[a] * cross(g[b], g[c]) + l[b] * cross(g[c], g[a]) + l[c] * cross(g[a], g[b]))
                    for i in range(p):
                        for j in range(p - i):
                            F.append(cross(grad(vF(j, a, b, c), V), grad(uF(i, a, b), V)))
                    N0 = g[a] * l[b] - l[a] * g[b]
                    for j in range(p):
                        F.append(curl3(N0 * vF(j, a, b, c), V))
                fields.append(F)
            self.faceDOFs = len(fields[0]) // 4

            uC = lambda i: leg.legIntS[i + 1].subs({x: l[0] - l[1], t: l[0] + l[1]}, simultaneous=True)
            vC = lambda j: l[2] * leg.legS[j].subs({x: 2 * l[2] - (1 - l[3]), t: 1 - l[3]}, simultaneous=True)
            wC = lambda k: l[3] * leg.leg[k].subs(x, 2 * l[3] - 1)
            N0 = g[0] * l[1] - l[0] * g[1]
            triples = [(i, j, k) for i in range(p - 1) for j in range(p - 1 - i) for k in range(p - 1 - i - j)]
            pairs = [(j, k) for j in range(p - 1) for k in range(p - 1 - j)]
            I = []
            for i, j, k in triples:
                I += [cross(grad(vC(j), V), grad(uC(i) * wC(k), V)),
                      cross(grad(wC(k), V), grad(uC(i) * vC(j), V))]
            I += [curl3(N0 * vC(j) * wC(k), V) for j, k in pairs]
            I += [wC(k) * cross(grad(uC(i), V), grad(vC(j), V)) for i, j, k in triples]
            I += [l[1] * wC(k) * cross(g[0], grad(vC(j), V)) for j, k in pairs]
            I += [l[1] * vC(j) * cross(g[0], g[3]) for j in range(p - 1)]
            self.interiorDOFs = len(I)
            fields = [F + I for F in fields]
            ops = [[sp.Matrix([div(f, V)]) for f in fs] for fs in fields]
            self.basis = VectorBasis(V, fields, ops)
        self.DOFsPerElement = self.basis.Ns
        return self

    def _check(self):
        if self.basis is None:
            self.compute_basis()

    def N(self, l):
        """Reference basis at ``l`` (Nq, dim): (2, Nq, dim, Ns)."""
        self._check()
        return self.basis.eval_fields(l)

    def divN(self, l):
        """Reference divergences at ``l``: (2, Nq, 1, Ns)."""
        self._check()
        return self.basis.eval_ops(l)

    # ---------------------------------------------------------- assembly
    def _data(self, phys, pIdx, order):
        g = phys.geometry
        wq, l = gauss_simplex(self.dim, order)
        return g, wq, l, g.refTet[pIdx], phys.DOFs.el2DOF[pIdx], g.detD[pIdx]

    def assemble_stiffness(self, phys, pIdx, mat):
        """``int mat div(phi_j) div(phi_i)``."""
        g, wq, l, refTet, dofs, detD = self._data(phys, pIdx, self.degreeStiff)
        B = self.divN(l)
        if callable(mat):
            elco = g.co[g.el[pIdx]]
            S = 0
            for q in range(wq.size):
                d = B[refTet, q]
                S = S + wq[q] * np.matmul(d.swapaxes(1, 2), material_times(mat(points(elco, l[q])), d))
            S = S / np.abs(detD)[:, None, None]
        else:
            S = ref_tensor_matrices(B, wq, refTet, geometry_factor(None, mat, 1 / np.abs(detD)))
        return to_sparse(S, dofs, phys.DOFs.Nd)

    def assemble_mass(self, phys, pIdx, mat):
        """``int mat phi_j . phi_i``."""
        g, wq, l, refTet, dofs, detD = self._data(phys, pIdx, self.degreeMass)
        Dk = g.Dk[pIdx]
        B = self.N(l)
        if callable(mat):
            elco = g.co[g.el[pIdx]]
            M = 0
            for q in range(wq.size):
                f = np.matmul(Dk, B[refTet, q])
                M = M + wq[q] * np.matmul(f.swapaxes(1, 2), material_times(mat(points(elco, l[q])), f))
            M = M / np.abs(detD)[:, None, None]
        else:
            M = ref_tensor_matrices(B, wq, refTet, geometry_factor(Dk, mat, 1 / np.abs(detD)))
        return to_sparse(M, dofs, phys.DOFs.Nd)

    def assemble_damping(self, phys, pIdx, mat):
        return None

    def volume_force(self, phys, f, pIdx):
        """``int f . phi_i``; ``f`` a constant vector, (Ne, dim), (Ne, Nq, dim) or f(X)."""
        g, wq, l, refTet, dofs, detD = self._data(phys, pIdx, self.degreeMass)
        Dk, B = g.Dk[pIdx], self.N(l)
        elco = g.co[g.el[pIdx]]
        F = 0
        for q in range(wq.size):
            phi = np.matmul(Dk, B[refTet, q])
            fq = HCurlElement._load_values(self, f, elco, l[q], q, len(pIdx), self.dim)
            F = F + wq[q] * np.einsum("ed,eds->es", fq, phi)
        return to_vector(F * np.sign(detD)[:, None], dofs, phys.DOFs.Nd)

    def evaluate(self, phys, u, l=None):
        """``X`` (Ne, Np, dim), field ``U`` (Ne, Np, dim) and ``divU`` (Ne, Np) at ``l``."""
        g = phys.geometry
        if l is None:
            l = np.full((1, self.dim), 1 / (self.dim + 1))
        l = np.atleast_2d(l)
        ue = np.asarray(u)[phys.DOFs.el2DOF]
        X = physical_points(g, l)
        U = np.einsum("eij,epj->epi", g.Dk, reference_values(self.N(l), g.refTet, ue)) / g.detD[:, None, None]
        D = reference_values(self.divN(l), g.refTet, ue)[..., 0] / g.detD[:, None]
        return X, U, D
