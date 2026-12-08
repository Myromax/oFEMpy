"""H(curl) elements with static condensation of the interior DOFs.

A copy of :mod:`ofempy.elements.hcurl` (same hierarchical basis) whose
assembly eliminates the interior (bubble) DOFs element by element.  The
global system only has the edge and face DOFs, which is the bulk of the
saving for high degrees (2D from degree 2, 3D from degree 3).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
import sympy as sp

from ..assembly import (as_values, geometry_factor, is_per_element, material_times, points, ref_tensor_matrices,
                        to_sparse, to_vector)
from ..legendre import LegPoly, t, x
from ..quadrature import gauss_simplex
from .base import cached_basis, physical_points, reference_values
from .vector import VectorBasis, curl2, curl3, grad, u, v, w

__all__ = ["HCurlCondensedElement"]


class HCurlCondensedElement:
    """H(curl) element of degree ``degree`` >= 0 with statically condensed interior DOFs.

    The basis is the one of :class:`~ofempy.HCurlElement` (edges, faces,
    interior).  The DOF handler numbers only the edge and face DOFs
    (``interiorDOFs`` is 0, ``condensedDOFs`` is the number of interior
    functions per element, ``DOFsPerElement`` the skeleton functions).
    ``N``/``curlN`` return the skeleton functions only, so boundary
    conditions work unchanged (the interior functions have no tangential
    trace).

    :meth:`PhysicalProblem.assemble` calls :meth:`assemble_condensed`.  For
    every element it forms ``A = S_e + mass_factor * M_e`` (``M_e`` only if
    the problem has a mass) and the load ``F``, and adds the Schur complement

        A_bb - A_bi A_ii^-1 A_ib,     F_b - A_bi A_ii^-1 F_i

    to the global system.  After assembly ``phys.S`` holds the condensed
    system ``S + mass_factor * M``, ``phys.M`` is ``None`` and ``phys.b`` the
    condensed load, so ``phys.solve()`` solves the full problem.
    ``mass_factor`` may be complex (e.g. ``1j * omega`` for eddy currents);
    change it and call ``assemble`` again for another frequency.

    The interior coefficients follow from the solution with
    :meth:`interior_values` (``u_i = A_ii^-1 (F_i - A_ib u_b)``);
    :meth:`evaluate` (and so ``tools.reconstruct`` / ``nodal_recovery``)
    does that automatically.

    Not applicable to eigenproblems and time stepping, which need ``S`` and
    ``M`` separately (the condensation depends on ``mass_factor``).  Without
    a mass, ``S_ii`` is singular from the degree on where interior gradient
    functions exist (2D degree 2, 3D degree 3): such parts need ``nograds``.

    **Gradient-free parts** (``nograds``: part names): for parts with only
    the curl-curl term (air in magnetostatics or eddy currents) the
    higher order gradient functions are dropped.  They have no curl, so
    ``curl u`` is unchanged and only the gauge of ``u`` is fixed:

    * the interior gradient functions of their elements are left out of
      the condensation (the remaining interior block of ``S`` is regular);
    * the higher edge and the gradient face DOFs whose elements all lie in
      such parts are fixed to 0 (``phys.DOFs.fixed``; listed in
      ``phys.dropped_gradient_dofs``), unless a Dirichlet condition sets
      them; entities touching other parts keep all functions;
    * the gradients of the hat functions (in the Whitney DOFs) remain in the
      kernel of ``S``.  ``gauge`` adds ``gauge / L^2 * M(nu)`` in these
      parts (``nu`` the stiffness parameter, ``L`` the diameter of the
      mesh's bounding box), which makes the system regular for the direct
      solver and changes ``curl u`` only by O(gauge).  ``gauge=0`` leaves
      the system singular (CG with a divergence free load still works).

    In parts with a mass term the gradients carry physics (``E = -j w A``,
    charges); do not list them in ``nograds``.
    """

    shape_function = "HCurl"
    nodeDOFs = 0
    static_condensation = True

    def __init__(self, dim: int, degree: int, mass_factor=1.0, nograds=(), gauge=1e-6):
        if dim not in (2, 3):
            raise ValueError("HCurlCondensedElement is implemented for dim = 2 and 3")
        if degree < 0:
            raise ValueError("degree must be >= 0")
        self.dim = dim
        self.degree = degree
        self.mass_factor = mass_factor
        self.nograds = (nograds,) if isinstance(nograds, (str, int)) else tuple(nograds)
        self.gauge = gauge
        d = max(degree, 1)
        # exact for constant materials on affine elements
        self.degreeMass = 2 * d
        self.degreeStiff = 2 * max(d - 1, 0)
        self.edgeDOFs = degree + 1
        self.faceDOFs = 0
        self.interiorDOFs = 0  # nothing is numbered globally for the interior
        self.condensedDOFs = 0
        self.DOFsPerElement = 0
        self.elementDOFs = 0
        self.basis = None

    # ------------------------------------------------------------- basis
    @cached_basis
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
            self.condensedDOFs = len(I)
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
            self.condensedDOFs = len(I)
            self._face_grad = np.array(Fgrad[: self.faceDOFs], dtype=bool)
            self._interior_grad = np.array(Igrad, dtype=bool)
        self.basis = VectorBasis(V, fields, ops)
        self.elementDOFs = self.basis.Ns
        self.DOFsPerElement = self.basis.Ns - self.condensedDOFs
        return self

    def _check(self):
        if self.basis is None:
            self.compute_basis()

    # ------------------------------------------------------ basis values
    def N_full(self, l):
        """Reference basis including the interior functions: (2, Nq, dim, elementDOFs)."""
        self._check()
        return self.basis.eval_fields(l)

    def curlN_full(self, l):
        """Reference curls including the interior functions: (2, Nq, 1|3, elementDOFs)."""
        self._check()
        return self.basis.eval_ops(l)

    def N(self, l):
        """Reference skeleton basis at ``l`` (Nq, dim): (2, Nq, dim, DOFsPerElement)."""
        return self.N_full(l)[..., : self.DOFsPerElement]

    def curlN(self, l):
        """Reference skeleton curls at ``l``: (2, Nq, 1|3, DOFsPerElement)."""
        return self.curlN_full(l)[..., : self.DOFsPerElement]

    # ------------------------------------------------- element matrices
    def _quad(self, order):
        return gauss_simplex(self.dim, order)

    def _stiffness_matrices(self, g, pIdx, mat):
        """``int mat curl(phi_j) . curl(phi_i)`` of all element functions: (Ne, Ns, Ns)."""
        wq, l = self._quad(self.degreeStiff)
        refTet, detD = g.refTet[pIdx], g.detD[pIdx]
        Dk = g.Dk[pIdx] if self.dim == 3 else None
        B = self.curlN_full(l)
        if callable(mat):
            elco = g.co[g.el[pIdx]]
            S = 0
            for q in range(wq.size):
                c = B[refTet, q]
                if Dk is not None:
                    c = np.matmul(Dk, c)
                S = S + wq[q] * np.matmul(c.swapaxes(1, 2), material_times(mat(points(elco, l[q])), c))
            return S / np.abs(detD)[:, None, None]
        return ref_tensor_matrices(B, wq, refTet, geometry_factor(Dk, mat, 1 / np.abs(detD)))

    def _mass_matrices(self, g, pIdx, mat):
        """``int mat phi_j . phi_i`` of all element functions: (Ne, Ns, Ns)."""
        wq, l = self._quad(self.degreeMass)
        refTet, detD, DinvT = g.refTet[pIdx], g.detD[pIdx], g.DinvT[pIdx]
        B = self.N_full(l)
        if callable(mat):
            elco = g.co[g.el[pIdx]]
            M = 0
            for q in range(wq.size):
                f = np.matmul(DinvT, B[refTet, q])
                M = M + wq[q] * np.matmul(f.swapaxes(1, 2), material_times(mat(points(elco, l[q])), f))
            return M * np.abs(detD)[:, None, None]
        return ref_tensor_matrices(B, wq, refTet, geometry_factor(DinvT, mat, np.abs(detD)))

    def _load_values(self, f, elco, lq, q, ne, nc):
        """Load values (Ne, nc) at quadrature point q."""
        if callable(f):
            val = as_values(f(points(elco, lq)))
        else:
            val = as_values(f)
            if val.ndim == 3:  # values at the quadrature points (Ne, Nq, nc)
                val = val[:, q]
        return np.broadcast_to(val.reshape(-1, nc) if val.ndim else val, (ne, nc))

    def _load_vectors(self, g, pIdx, f):
        """``int f . phi_i`` of all element functions: (Ne, Ns)."""
        wq, l = self._quad(self.degreeMass)
        refTet, detD, DinvT = g.refTet[pIdx], g.detD[pIdx], g.DinvT[pIdx]
        B = self.N_full(l)
        elco = g.co[g.el[pIdx]]
        F = 0
        for q in range(wq.size):
            phi = np.matmul(DinvT, B[refTet, q])
            fq = self._load_values(f, elco, l[q], q, len(pIdx), self.dim)
            F = F + wq[q] * np.einsum("ed,eds->es", fq, phi)
        return F * np.abs(detD)[:, None]

    def _system_matrices(self, phys, pIdx, mat_s, mat_m, gauge, mass_factor):
        """``S_e + mass_factor * M_e + gauge * M_e(mat_s)`` (Ne, Ns, Ns).

        ``mat_m`` ``None`` without a mass, ``gauge`` 0 outside the
        gradient-free parts.
        """
        g = phys.geometry
        A = self._stiffness_matrices(g, pIdx, mat_s)
        if mat_m is not None:
            A = A + mass_factor * self._mass_matrices(g, pIdx, mat_m)
        if gauge:
            A = A + gauge * self._mass_matrices(g, pIdx, mat_s)
        return A

    # ---------------------------------------------------------- assembly
    def _nograd_parts(self, g):
        """Indices of the gradient-free parts."""
        return {g._part_index(p) for p in self.nograds}

    def _part_data(self, phys, i, part):
        """Materials, load, gauge factor and kept interior functions of part ``i``."""
        g = phys.geometry
        mat_s = phys._parameter(part, phys.paraS)
        mat_m = phys._parameter(part, phys.paraM) if phys.has_mass else None
        force = part.force.value if part.force is not None else None
        keep = np.arange(self.condensedDOFs)
        gauge = 0.0
        if i in self._nograd_parts(g):
            keep = keep[~self._interior_grad]
            diam = np.linalg.norm(np.ptp(g.co, axis=0))
            gauge = self.gauge / diam**2
        elif mat_m is None and self._interior_grad.any():
            raise ValueError(f"part {part.name!r} has no mass term: its interior gradient functions make the "
                             f"interior block of S singular; list it in nograds")
        return mat_s, mat_m, force, keep, gauge

    def _dropped_dofs(self, phys):
        """Higher edge and gradient face DOFs whose elements all lie in gradient-free parts."""
        g, dofs = phys.geometry, phys.DOFs
        nog = self._nograd_parts(g)
        if not nog:
            return np.zeros(0, dtype=np.int64)
        grad = np.zeros(dofs.Nd, dtype=bool)
        grad[dofs.e2DOF[:, 1:].ravel()] = True
        if dofs.f2DOF is not None and self._face_grad.any():
            grad[dofs.f2DOF[:, self._face_grad].ravel()] = True
        for i, part in enumerate(g.parts):
            if i not in nog:
                grad[dofs.el2DOF[part.elements].ravel()] = False
        return np.flatnonzero(grad)

    def _chunks(self, phys, n):
        """Slices of at most ``assembly_chunk`` elements and ``assembly_entries`` matrix entries."""
        ns = max(self.elementDOFs, 1)
        c = max(1, min(phys.assembly_chunk, phys.assembly_entries // (ns * ns)))
        return [slice(s, min(s + c, n)) for s in range(0, n, c)]

    @staticmethod
    def _slice(mat, k, n):
        """Per element material values of a part ((n,) or (n, d, d)) restricted to the chunk ``k``."""
        return mat[k] if is_per_element(mat, n) else mat

    @staticmethod
    def _slice_force(f, k, n):
        """Per element loads of a part ((n, dim) or (n, Nq, dim)) restricted to the chunk ``k``."""
        if isinstance(f, np.ndarray) and f.ndim >= 2 and f.shape[0] == n:
            return f[k]
        return f

    def assemble_condensed(self, phys):
        """Condensed system of all parts: returns ``S``, ``SPart``, ``b``, ``F`` (dict of part loads).

        Also sets ``phys.interior_load`` (Nint, condensedDOFs) = ``A_ii^-1 F_i``
        and ``phys.condensation`` (the materials, ``mass_factor`` and gauge
        used), which :meth:`interior_values` needs, and fixes the dropped
        gradient DOFs of the gradient-free parts (``phys.dropped_gradient_dofs``).
        Call it through :meth:`PhysicalProblem.assemble` (after the fixed
        DOFs are reset, before the boundary conditions).
        """
        self._check()
        if not phys.has_stiffness:
            raise ValueError("HCurlCondensedElement needs has_stiffness=True")
        g, nd = phys.geometry, phys.DOFs.Nd
        el2DOF = phys.DOFs.el2DOF
        dropped = self._dropped_dofs(phys)
        phys.DOFs.fixed[dropped] = True
        phys.dropped_gradient_dofs = dropped
        mf = self.mass_factor
        # recovery uses these, not the mesh's materials at that time (they may change)
        data = [self._part_data(phys, i, part) for i, part in enumerate(g.parts)]
        phys.condensation = {"parts": data, "mass_factor": mf}
        dtype = np.result_type(float, mf)
        z_all = np.zeros((g.Nint, self.condensedDOFs), dtype=dtype)
        S, SPart, F = None, [], {}
        b = np.zeros(nd, dtype=dtype)
        for i, part in enumerate(g.parts):
            pIdx = part.elements
            n = len(pIdx)
            mat_s, mat_m, force, keep, gauge = data[i]
            Spart, bpart = None, np.zeros(nd, dtype=dtype)
            for k in self._chunks(phys, n):
                e = pIdx[k]
                A = self._system_matrices(phys, e, self._slice(mat_s, k, n),
                                          None if mat_m is None else self._slice(mat_m, k, n), gauge, mf)
                Fe = None if force is None else self._load_vectors(g, e, self._slice_force(force, k, n))
                Ac, Fc, z = self._condense(A, Fe, keep, part.name)
                Ac = to_sparse(Ac, el2DOF[e], nd)
                Spart = Ac if Spart is None else Spart + Ac
                if Fc is not None:
                    bpart += to_vector(Fc, el2DOF[e], nd)
                    if z is not None:
                        z_all[np.ix_(e, keep)] = z
            if Spart is None:
                Spart = sps.csr_array((nd, nd), dtype=dtype)
            SPart.append(Spart)
            S = Spart if S is None else S + Spart
            if force is not None:
                F[i] = bpart
                b = b + bpart
        phys.interior_load = z_all
        if S is None:
            S = sps.csr_array((nd, nd), dtype=dtype)
        return S, SPart, b, F

    @staticmethod
    def _interior_solve(Aii, rhs, part_name):
        try:
            return np.linalg.solve(Aii, rhs)
        except np.linalg.LinAlgError:
            raise ValueError(f"the interior block of an element in part {part_name!r} is singular (a zero mass "
                             f"parameter?); list the part in nograds") from None

    def _condense(self, A, Fe=None, keep=None, part_name=""):
        """Schur complement of the element matrices ``A`` (Ne, Ns, Ns) and loads ``Fe`` (Ne, Ns).

        ``keep``: local indices of the interior functions to condense (all
        by default; the others are left out of the element).  Returns
        ``A_bb - A_bi A_ii^-1 A_ib``, ``F_b - A_bi A_ii^-1 F_i`` (``None``
        without loads) and ``A_ii^-1 F_i`` (Ne, len(keep)).
        """
        nb = self.DOFsPerElement
        if keep is None:
            keep = np.arange(self.condensedDOFs)
        if keep.size == 0:
            return A[:, :nb, :nb], None if Fe is None else Fe[:, :nb], None
        ii = nb + keep
        Abi, Aii = A[:, :nb, ii], A[:, ii[:, None], ii]
        rhs = A[:, ii, :nb]
        if Fe is not None:
            rhs = np.concatenate([rhs, Fe[:, ii, None]], axis=2)
        X = self._interior_solve(Aii, rhs, part_name)  # (Ne, nk, nb [+1])
        Ac = A[:, :nb, :nb] - np.matmul(Abi, X[:, :, :nb])
        if Fe is None:
            return Ac, None, None
        z = X[:, :, nb]
        return Ac, Fe[:, :nb] - np.einsum("ebi,ei->eb", Abi, z), z

    def interior_values(self, phys, u):
        """Interior coefficients (Nint, condensedDOFs) of the solution with skeleton DOFs ``u``.

        ``u_i = A_ii^-1 (F_i - A_ib u_b)`` per element, with the element
        matrices recomputed (they are not stored) from the materials,
        ``mass_factor`` and loads of the last :meth:`PhysicalProblem.assemble`
        of ``phys``.  The interior gradient functions of gradient-free parts
        get 0.
        """
        self._check()
        g, nb, ni = phys.geometry, self.DOFsPerElement, self.condensedDOFs
        cond = getattr(phys, "condensation", None)
        if cond is None:
            raise RuntimeError("call phys.assemble() before recovering the interior DOFs")
        mf = cond["mass_factor"]
        u = np.asarray(u)
        z_all = phys.interior_load
        dtype = np.result_type(u.dtype, mf, z_all.dtype)
        ui = np.zeros((g.Nint, ni), dtype=dtype)
        if ni == 0:
            return ui
        el2DOF = phys.DOFs.el2DOF
        for i, part in enumerate(g.parts):
            pIdx = part.elements
            n = len(pIdx)
            mat_s, mat_m, _, keep, gauge = cond["parts"][i]
            if keep.size == 0:
                continue
            ii = nb + keep
            for k in self._chunks(phys, n):
                e = pIdx[k]
                A = self._system_matrices(phys, e, self._slice(mat_s, k, n),
                                          None if mat_m is None else self._slice(mat_m, k, n), gauge, mf)
                X = self._interior_solve(A[:, ii[:, None], ii], A[:, ii, :nb], part.name)
                ui[np.ix_(e, keep)] = z_all[np.ix_(e, keep)] - np.einsum("eib,eb->ei", X, u[el2DOF[e]])
        return ui

    def element_coefficients(self, phys, u, interior=None):
        """Coefficients of all element functions (Nint, elementDOFs): ``u[el2DOF]`` and the interior."""
        if interior is None:
            interior = self.interior_values(phys, u)
        ub = np.asarray(u)[phys.DOFs.el2DOF]
        return np.concatenate([ub, interior.astype(np.result_type(ub, interior), copy=False)], axis=1)

    # ------------------------------------------------ auxiliary spaces
    def ams(self, phys):
        """Discrete gradient ``G`` of the skeleton space (Nd x (Nco + Nd - Ned)).

        As :meth:`HCurlElement.ams` without the interior functions (they are
        not global DOFs): node columns in the Whitney DOFs, then the identity
        on the higher edge and the gradient face functions.  For the
        condensed system this is the gradient map of the skeleton DOFs; it
        is not an exact kernel of the Schur complement.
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
        gd = np.concatenate(grad_dofs).astype(np.int64)
        rows.append(gd)
        cols.append(nco + gd - ned)
        vals.append(np.ones(gd.size))
        return sps.csr_array((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(nd, nco + nd - ned))

    # -------------------------------------------------------- evaluation
    def evaluate(self, phys, u, l=None, interior=None):
        """Field and curl of ``u`` at the reference points ``l`` (Np, dim) of every element.

        ``u`` holds the skeleton DOFs; the interior coefficients are
        recovered with :meth:`interior_values` unless given as ``interior``
        (Nint, condensedDOFs).  Returns ``X`` (Ne, Np, dim), ``U``
        (Ne, Np, dim) and ``curlU`` (Ne, Np) in 2D or (Ne, Np, 3) in 3D.
        """
        g = phys.geometry
        if l is None:
            l = np.full((1, self.dim), 1 / (self.dim + 1))
        l = np.atleast_2d(l)
        ue = self.element_coefficients(phys, u, interior)
        X = physical_points(g, l)
        U = np.einsum("eij,epj->epi", g.DinvT, reference_values(self.N_full(l), g.refTet, ue))
        C = reference_values(self.curlN_full(l), g.refTet, ue) / g.detD[:, None, None]
        if self.dim == 3:
            C = np.einsum("eij,epj->epi", g.Dk, C)
        else:
            C = C[..., 0]
        return X, U, C

    def curl(self, phys, u, l=None, interior=None):
        """``X, curl u`` at the reference points ``l``."""
        X, _, C = self.evaluate(phys, u, l, interior)
        return X, C
