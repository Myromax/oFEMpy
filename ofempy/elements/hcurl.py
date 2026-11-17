"""Hierarchical H(curl) (Nedelec) elements, port of elements/HCurlElement.m."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
import sympy as sp

from ..assembly import geometry_factor, material_times, points, ref_tensor_matrices, to_sparse, to_vector
from ..legendre import LegPoly, t, x
from ..quadrature import gauss_simplex
from .vector import VectorBasis, cross, curl2, curl3, grad, u, v, w

__all__ = ["HCurlElement"]


class HCurlElement:
    """H(curl) conforming element of degree ``degree`` >= 0 in 2D and 3D.

    Degree 0 are the Whitney (lowest order Nedelec) functions; degree p
    spans the complete polynomials of degree p.  Basis order per element:
    edges (degree first: the Whitney functions, then the gradients of the
    H1 edge functions), faces (3D, face first), interior; ``edgeDOFs`` is
    p + 1.  Two ``refTet`` variants as for H1 (they differ in 3D only).

    Maps: ``N = DinvT N_ref`` (covariant Piola), ``curl N = curl_ref / detD``
    in 2D (scalar) and ``Dk curl_ref / detD`` in 3D.
    """

    shape_function = "HCurl"
    nodeDOFs = 0

    def __init__(self, dim: int, degree: int):
        if dim not in (2, 3):
            raise ValueError("HCurlElement is implemented for dim = 2 and 3")
        if degree < 0:
            raise ValueError("degree must be >= 0")
        self.dim = dim
        self.degree = degree
        d = max(degree, 1)
        # exact for constant materials on affine elements
        self.degreeMass = 2 * d
        self.degreeStiff = 2 * max(d - 1, 0)
        self.edgeDOFs = degree + 1
        self.faceDOFs = 0
        self.interiorDOFs = 0
        self.DOFsPerElement = 0
        self.basis = None

    # ------------------------------------------------------------- basis
    def compute_basis(self):
        p = self.degree
        leg = LegPoly().compute_polynomials(p + 2)

        def legIntS(i, a, b):
            return leg.legIntS[i + 1].subs({x: a - b, t: a + b}, simultaneous=True)

        if self.dim == 2:
            V = (u, v)
            l = [1 - u - v, u, v]
            g = [grad(li, V) for li in l]
            W = lambda a, b: l[b] * g[a] - l[a] * g[b]
            ke = [(0, 1), (0, 2), (1, 2)]
            E = [W(a, b) for a, b in ke]
            E += [grad(legIntS(i, l[a], l[b]), V) for i in range(p) for a, b in ke]
            I, Igrad = [], []
            for i in range(p - 1):
                for j in range(p - i - 1):
                    m = legIntS(i, l[1], l[0])
                    n = l[2] * leg.leg[j].subs(x, 2 * l[2] - 1)
                    gm, gn = grad(m, V), grad(n, V)
                    I += [gm * n + m * gn, gm * n - m * gn]  # the first is grad(m n)
                    Igrad += [True, False]
                    if i == 0:
                        I.append((g[0] * l[1] - l[0] * g[1]) * n)
                        Igrad.append(False)
            fields = [E + I] * 2
            self._face_grad = np.zeros(0, dtype=bool)
            self._interior_grad = np.array(Igrad, dtype=bool)
            ops = [[sp.Matrix([curl2(f, V)]) for f in fs] for fs in fields]
            self.interiorDOFs = len(I)
        else:
            V = (u, v, w)
            l = [1 - u - v - w, u, v, w]
            g = [grad(li, V) for li in l]
            W = lambda a, b: l[b] * g[a] - l[a] * g[b]
            ke = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
            kf = ([(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)],
                  [(0, 2, 1), (0, 1, 3), (0, 2, 3), (2, 1, 3)])
            fields = []
            I, Igrad = [], []
            for i in range(p - 2):
                for j in range(p - 2 - i):
                    for k in range(p - 2 - i - j):
                        m = legIntS(i, l[0], l[1])
                        n = l[2] * leg.legS[j].subs({x: 2 * l[2] - (1 - l[3]), t: 1 - l[3]}, simultaneous=True)
                        q = l[3] * leg.leg[k].subs(x, 2 * l[3] - 1)
                        gm, gn, gq = grad(m, V), grad(n, V), grad(q, V)
                        I += [grad(m * n * q, V),
                              gm * n * q - m * gn * q + m * n * gq,
                              gm * n * q + m * gn * q - m * n * gq]
                        Igrad += [True, False, False]
                        if i == 0:
                            I.append((l[1] * g[0] - l[0] * g[1]) * n * q)
                            Igrad.append(False)
            for r in range(2):
                E = [W(a, b) for a, b in ke]
                if r == 1:
                    E[3] = W(2, 1)
                for i in range(p):
                    for k, (a, b) in enumerate(ke):
                        if r == 1 and k == 3:
                            a, b = b, a
                        E.append(grad(legIntS(i, l[a], l[b]), V))
                F, Fgrad = [], []
                for a, b, c in kf[r]:
                    for i in range(p - 1):
                        for j in range(p - i - 1):
                            m = legIntS(i, l[a], l[b])
                            n = l[c] * leg.legS[j].subs({x: l[c] - l[a] - l[b], t: l[c] + l[a] + l[b]},
                                                         simultaneous=True)
                            gm, gn = grad(m, V), grad(n, V)
                            F += [grad(m * n, V), gn * m - n * gm]
                            Fgrad += [True, False]
                            if i == 0:
                                F.append((g[a] * l[b] - l[a] * g[b]) * n)
                                Fgrad.append(False)
                fields.append(E + F + I)
            ops = [[curl3(f, V) for f in fs] for fs in fields]
            self.faceDOFs = len(F) // 4
            self.interiorDOFs = len(I)
            self._face_grad = np.array(Fgrad[: self.faceDOFs], dtype=bool)
            self._interior_grad = np.array(Igrad, dtype=bool)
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

    def curlN(self, l):
        """Reference curls at ``l``: (2, Nq, 1, Ns) in 2D, (2, Nq, 3, Ns) in 3D."""
        self._check()
        return self.basis.eval_ops(l)

    # ---------------------------------------------------------- assembly
    def _data(self, phys, pIdx, order):
        g = phys.geometry
        wq, l = gauss_simplex(self.dim, order)
        return g, wq, l, g.refTet[pIdx], phys.DOFs.el2DOF[pIdx], g.detD[pIdx]

    def assemble_stiffness(self, phys, pIdx, mat):
        """``int mat curl(phi_j) . curl(phi_i)``."""
        g, wq, l, refTet, dofs, detD = self._data(phys, pIdx, self.degreeStiff)
        Dk = g.Dk[pIdx] if self.dim == 3 else None
        B = self.curlN(l)
        if callable(mat):
            elco = g.co[g.el[pIdx]]
            S = 0
            for q in range(wq.size):
                c = B[refTet, q]
                if Dk is not None:
                    c = np.matmul(Dk, c)
                S = S + wq[q] * np.matmul(c.swapaxes(1, 2), material_times(mat(points(elco, l[q])), c))
            S = S / np.abs(detD)[:, None, None]
        else:
            S = ref_tensor_matrices(B, wq, refTet, geometry_factor(Dk, mat, 1 / np.abs(detD)))
        return to_sparse(S, dofs, phys.DOFs.Nd)

    def assemble_mass(self, phys, pIdx, mat):
        """``int mat phi_j . phi_i``."""
        g, wq, l, refTet, dofs, detD = self._data(phys, pIdx, self.degreeMass)
        DinvT = g.DinvT[pIdx]
        B = self.N(l)
        if callable(mat):
            elco = g.co[g.el[pIdx]]
            M = 0
            for q in range(wq.size):
                f = np.matmul(DinvT, B[refTet, q])
                M = M + wq[q] * np.matmul(f.swapaxes(1, 2), material_times(mat(points(elco, l[q])), f))
            M = M * np.abs(detD)[:, None, None]
        else:
            M = ref_tensor_matrices(B, wq, refTet, geometry_factor(DinvT, mat, np.abs(detD)))
        return to_sparse(M, dofs, phys.DOFs.Nd)

    def assemble_damping(self, phys, pIdx, mat):
        return None

    def assemble_velocity_term(self, phys, pIdx, mat, vel):
        """``int phi_i . mat (vel x curl(phi_j))`` for a constant 3-vector ``vel``.

        In 2D the fields get a zero third component and
        ``curl phi = (0, 0, curl)``.
        """
        g, wq, l, refTet, dofs, detD = self._data(phys, pIdx, self.degreeMass)
        DinvT = g.DinvT[pIdx]
        BN, BC = self.N(l), self.curlN(l)
        vel = np.asarray(vel, dtype=float).reshape(3)
        elco = g.co[g.el[pIdx]] if callable(mat) else None
        ne, ns = len(pIdx), self.DOFsPerElement
        D = 0
        for q in range(wq.size):
            f = np.matmul(DinvT, BN[refTet, q])
            c = BC[refTet, q]
            if self.dim == 3:
                c = np.matmul(g.Dk[pIdx], c) / detD[:, None, None]
            else:
                f = np.concatenate([f, np.zeros((ne, 1, ns))], axis=1)
                c = np.concatenate([np.zeros((ne, 2, ns)), c / detD[:, None, None]], axis=1)
            vc = np.cross(vel[None, :, None], c, axisa=1, axisb=1, axisc=1)
            m = mat(points(elco, l[q])) if callable(mat) else mat
            D = D + wq[q] * np.matmul(f.swapaxes(1, 2), material_times(m, vc))
        return to_sparse(D * np.abs(detD)[:, None, None], dofs, phys.DOFs.Nd)

    def _load_values(self, f, elco, lq, q, ne, nc):
        """Load values (Ne, nc) at quadrature point q."""
        if callable(f):
            val = np.asarray(f(points(elco, lq)), dtype=float)
        else:
            val = np.asarray(f, dtype=float)
            if val.ndim == 3:  # values at the quadrature points (Ne, Nq, nc)
                val = val[:, q]
        return np.broadcast_to(val.reshape(-1, nc) if val.ndim else val, (ne, nc))

    def volume_force(self, phys, f, pIdx):
        """``int f . phi_i``; ``f`` a constant vector, (Ne, dim), (Ne, Nq, dim) or f(X)."""
        g, wq, l, refTet, dofs, detD = self._data(phys, pIdx, self.degreeMass)
        DinvT, B = g.DinvT[pIdx], self.N(l)
        elco = g.co[g.el[pIdx]]
        F = 0
        for q in range(wq.size):
            phi = np.matmul(DinvT, B[refTet, q])
            fq = self._load_values(f, elco, l[q], q, len(pIdx), self.dim)
            F = F + wq[q] * np.einsum("ed,eds->es", fq, phi)
        return to_vector(F * np.abs(detD)[:, None], dofs, phys.DOFs.Nd)

    def derivative_force(self, phys, f, pIdx):
        """``int f . curl(phi_i)``; ``f`` scalar in 2D, a vector in 3D."""
        g, wq, l, refTet, dofs, detD = self._data(phys, pIdx, self.degreeMass)
        B = self.curlN(l)
        elco = g.co[g.el[pIdx]]
        nc = 1 if self.dim == 2 else 3
        F = 0
        for q in range(wq.size):
            c = B[refTet, q]
            if self.dim == 3:
                c = np.matmul(g.Dk[pIdx], c)
            fq = self._load_values(f, elco, l[q], q, len(pIdx), nc)
            F = F + wq[q] * np.einsum("ed,eds->es", fq, c)
        # curl phi = (Dk) curl_ref / detD and dx = |detD| dx_ref
        return to_vector(F * np.sign(detD)[:, None], dofs, phys.DOFs.Nd)

    # ------------------------------------------------ auxiliary spaces
    def ams(self, phys):
        """Discrete gradient ``G`` (Nd x (Nco + Nd - Ned)), MATLAB ``HCurlElement.AMS``.

        Columns: the mesh nodes (gradients of the hat functions, expressed
        in the Whitney DOFs: -1 at the first, +1 at the second edge node),
        then one column per non-Whitney DOF, which is the identity on the
        DOFs whose basis function is a gradient (higher edge functions, the
        gradient face and interior functions) and zero otherwise.  Zero
        columns are dropped by the preconditioners.

        Unlike AMS.m, the gradient functions are marked while the basis is
        built; AMS.m's stencil has the wrong size for the 2D interior
        functions of degree >= 3.
        """
        self._check()
        g, dofs = phys.geometry, phys.DOFs
        ned, nco, nd = g.Ned, g.Nco, dofs.Nd
        e = np.arange(ned)
        rows = [e, e]
        cols = [g.ed[:, 0].astype(np.int64), g.ed[:, 1].astype(np.int64)]
        vals = [-np.ones(ned), np.ones(ned)]
        grad_dofs = [dofs.e2DOF[:, 1:].ravel()]
        if dofs.f2DOF is not None and self._face_grad.any():
            grad_dofs.append(dofs.f2DOF[:, self._face_grad].ravel())
        if dofs.i2DOF is not None and self._interior_grad.any():
            grad_dofs.append(dofs.i2DOF[:, self._interior_grad].ravel())
        gd = np.concatenate(grad_dofs).astype(np.int64)
        rows.append(gd)
        cols.append(nco + gd - ned)
        vals.append(np.ones(gd.size))
        return sps.csr_array((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(nd, nco + nd - ned))

    # -------------------------------------------------------- evaluation
    def evaluate(self, phys, u, l=None):
        """Field and curl of ``u`` at the reference points ``l`` (Np, dim) of every element.

        Returns ``X`` (Ne, Np, dim), ``U`` (Ne, Np, dim) and ``curlU``
        (Ne, Np) in 2D or (Ne, Np, 3) in 3D.  ``l`` defaults to the centroid.
        """
        g = phys.geometry
        if l is None:
            l = np.full((1, self.dim), 1 / (self.dim + 1))
        l = np.atleast_2d(l)
        ue = np.asarray(u)[phys.DOFs.el2DOF]
        BN, BC = self.N(l)[g.refTet], self.curlN(l)[g.refTet]  # (Ne, Np, ., Ns)
        X = np.stack([points(g.co[g.el], lq) for lq in l], axis=1)
        U = np.einsum("eij,epjs,es->epi", g.DinvT, BN, ue)
        C = np.einsum("epcs,es->epc", BC, ue) / g.detD[:, None, None]
        if self.dim == 3:
            C = np.einsum("eij,epj->epi", g.Dk, C)
        else:
            C = C[..., 0]
        return X, U, C

    def curl(self, phys, u, l=None):
        """``X, curl u`` at the reference points ``l`` (as HCurlElement.curl)."""
        X, _, C = self.evaluate(phys, u, l)
        return X, C
