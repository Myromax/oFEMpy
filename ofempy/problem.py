"""Assembly and solution of a problem, port of ofem_v2.Physical_Problem."""

from __future__ import annotations

import warnings

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from .assembly import is_per_element
from .boundary import FixedBoundary, MixedBoundary, NaturalBoundary
from .linalg import direct_threads, krylov_threads

__all__ = ["InitialCondition", "PhysicalProblem"]


class InitialCondition:
    """Initial value for :meth:`PhysicalProblem.parabolic_solve` (Initial_Condition.m)."""

    def __init__(self, value):
        self.value = value


class PhysicalProblem:
    """Stiffness / mass system of one element type on a geometry.

    Usage follows the MATLAB class::

        phys = PhysicalProblem(fe, mesh, has_stiffness=True, has_mass=False)
        phys.attach_dof_handler(dofs)
        mesh.set_material("Paper", Material(epsilon=1e-4))
        phys.set_para_s("epsilon")
        phys.set_boundary_condition(Dirichlet(0, "left", mesh))
        dofs.generate_dofs()
        phys.assemble()
        phys.solve()

    After ``assemble``: ``S``, ``M`` (sparse CSR or ``None``), the per
    part matrices ``SPart``/``MPart`` (sharing memory with ``S``/``M`` when
    there is only one part), the right hand side ``b`` with the Dirichlet
    values lifted, and ``u`` holding the Dirichlet values.

    With an element that condenses its interior DOFs
    (:class:`~ofempy.elements.HCurlCondensedElement`), ``S`` is the
    condensed system ``S + mass_factor * M`` and ``M`` is ``None``.
    """

    #: elements per call of the element assembly routines; the element
    #: matrices, triplets and conversion memory exist only for one chunk
    assembly_chunk = 1_000_000
    #: bound on the element matrix entries (elements x Ns^2) per chunk, about
    #: 36 bytes each with the triplets (high degrees get smaller chunks)
    assembly_entries = 2**25

    def __init__(self, element, geometry, has_stiffness=True, has_mass=False, has_damping=False):
        self.element = element
        self.geometry = geometry
        self.has_stiffness = bool(has_stiffness)
        self.has_mass = bool(has_mass)
        self.has_damping = bool(has_damping)
        self.paraS = self.paraM = self.paraD = None
        self.DOFs = None
        self.S = self.M = self.D = self.M_robin = None
        self.SPart, self.MPart, self.F = [], [], {}
        self.b_r, self.M_robinPart = {}, {}
        self.b = None
        self.u = np.zeros(geometry.Nco)

    # ------------------------------------------------------------ set up
    def set_para_s(self, name):
        self.paraS = name

    def set_para_m(self, name):
        self.paraM = name

    def attach_dof_handler(self, dofs):
        self.DOFs = dofs

    def set_boundary_condition(self, bc):
        self.geometry.bd[bc.index].condition = bc

    @property
    def conditions(self):
        return [(i, b.condition) for i, b in enumerate(self.geometry.bd) if b.condition is not None]

    def _parameter(self, part, name):
        if part.material is None:
            raise ValueError(f"part {part.name!r} has no material; use mesh.set_material")
        try:
            return getattr(part.material, name)
        except AttributeError:
            raise AttributeError(f"material of part {part.name!r} has no parameter {name!r}") from None

    def check_boundaries(self, interactive=False):
        """Resolve boundaries that share nodes.

        Two fixed (Dirichlet) boundaries sharing nodes (or, for the trace
        conditions of H(curl) / H(div), edges) would add their values twice,
        so the later one loses the shared entities (or, with
        ``interactive=True``, the user chooses, like MATLAB's default).
        Natural and mixed boundaries are left untouched (MATLAB removed
        shared nodes from whichever came later, which could free a node of
        a Dirichlet boundary).
        """
        fixed = [(i, c) for i, c in self.conditions if isinstance(c, FixedBoundary)]
        for a in range(len(fixed)):
            for b in range(a + 1, len(fixed)):
                ci, cj = fixed[a][1], fixed[b][1]
                if not ci.shares_entities(cj):
                    continue
                keep_first = True
                if interactive:
                    while True:
                        ans = input(f"Boundaries {ci.name!r} and {cj.name!r} share nodes or edges. "
                                    f"Keep [1] {ci.name} or [2] {cj.name}? ")
                        if ans.strip() in ("1", "2"):
                            keep_first = ans.strip() == "1"
                            break
                else:
                    warnings.warn(f"boundaries {ci.name!r} and {cj.name!r} share nodes or edges; "
                                  f"they keep the values of {ci.name!r}", stacklevel=3)
                (cj if keep_first else ci).remove_entities(ci if keep_first else cj)

    # ---------------------------------------------------------- assembly
    def assemble(self, interactive=False):
        self.check_boundaries(interactive)
        g, nd = self.geometry, self.DOFs.Nd
        if self.DOFs.el2DOF is None:
            raise RuntimeError("call DOFHandler.generate_dofs() before assemble()")
        self.DOFs.fixed[:] = False
        self.SPart, self.MPart, self.F = [], [], {}
        self.b_r, self.M_robinPart = {}, {}
        self.S = self.M = self.D = None
        self.b = np.zeros(nd)
        self.u = np.zeros(nd)

        def add(total, part):
            return part if total is None else total + part

        condensed = getattr(self.element, "static_condensation", False)
        if condensed:
            # S + mass_factor * M with the interior DOFs eliminated per element
            self.S, self.SPart, self.b, self.F = self.element.assemble_condensed(self)
            self.u = self.u.astype(self.b.dtype)

        for i, part in enumerate(g.parts if not condensed else ()):
            pIdx = part.elements
            if self.has_stiffness:
                Si = self._assemble_chunked(self.element.assemble_stiffness, pIdx,
                                            self._parameter(part, self.paraS))
                self.SPart.append(Si)
                self.S = add(self.S, Si)
            if self.has_mass:
                Mi = self._assemble_chunked(self.element.assemble_mass, pIdx,
                                            self._parameter(part, self.paraM))
                self.MPart.append(Mi)
                self.M = add(self.M, Mi)
            if part.force is not None:
                self.F[i] = part.force.force(self, pIdx)
                self.b = self.b + self.F[i]

        empty = sps.csr_array((nd, nd))
        self.S = empty if self.S is None else self.S
        self.M_robin = None
        for i, c in self.conditions:
            if isinstance(c, FixedBoundary):
                self.u = self.u + c.load_vector(self)
            elif isinstance(c, NaturalBoundary):
                self.b = self.b + c.load_vector(self)
            elif isinstance(c, MixedBoundary):
                self.b_r[i] = c.load_vector(self)
                self.b = self.b + self.b_r[i]
                self.M_robinPart[i] = c.assemble_mass(self)
                self.M_robin = add(self.M_robin, self.M_robinPart[i])

        if np.any(self.u):
            # lift the Dirichlet values without forming S+M+D+M_robin
            for A in (self.S, self.M, self.D, self.M_robin):
                if A is not None:
                    self.b = self.b - A @ self.u
        return self

    def _assemble_chunked(self, fun, pIdx, mat):
        """``fun(self, pIdx, mat)`` in chunks of elements, summed.

        A chunk has at most ``assembly_chunk`` elements and
        ``assembly_entries`` element matrix entries.  The chunk matrices are
        summed pairwise (like a binary counter), which keeps the cost of the
        sums at O(nnz log(chunks)) instead of O(nnz chunks).
        """
        n = len(pIdx)
        ns = max(self.DOFs.el2DOF.shape[1], 1)
        c = max(1, min(self.assembly_chunk, self.assembly_entries // (ns * ns)))
        if n <= c:
            return fun(self, pIdx, mat)
        per_element = is_per_element(mat, n)
        stack = []  # (level, partial sum)
        for s in range(0, n, c):
            k = slice(s, min(s + c, n))
            A, level = fun(self, pIdx[k], mat[k] if per_element else mat), 0
            while stack and stack[-1][0] == level:
                A, level = stack.pop()[1] + A, level + 1
            stack.append((level, A))
        A = stack.pop()[1]
        while stack:
            A = stack.pop()[1] + A
        return A

    # ------------------------------------------------------------- solve
    def system_matrix(self):
        """``S + M + D + M_robin`` (the terms that exist)."""
        A = self.S
        for B in (self.M, self.D, self.M_robin):
            if B is not None:
                A = A + B
        return A

    def _lifted_rhs(self, A, free):
        """Right hand side for ``A`` with the Dirichlet values of ``u`` lifted.

        ``assemble`` lifted them with ``system_matrix()``; for another matrix
        (e.g. ``S`` alone while a mass or Robin matrix exists) the lifting is
        redone with ``A``, else the Dirichlet values would be wrong.
        """
        uD = self.u.copy()
        uD[free] = 0
        if not np.any(uD):
            return self.b
        L = self.system_matrix()
        if L is A:
            return self.b
        return self.b + L @ uD - A @ uD

    def solve(self, matrix=None, method="direct", tol=1e-10, maxiter=5000):
        """Solve for the free DOFs; ``u`` keeps the Dirichlet values.

        By default only ``S`` is used, as in Physical_Problem.solve; pass
        ``matrix=phys.system_matrix()`` to include mass and Robin terms (or
        any other matrix, e.g. ``S + 1j * omega * M``; ``u`` becomes complex
        if the system is).  The Dirichlet values are lifted with the matrix
        that is solved (Physical_Problem lifted them with ``S + M + D +
        M_robin`` but solved with ``S``).

        ``method``: ``"direct"`` (SuperLU) or ``"cg"`` (conjugate gradients
        with smoothed aggregation AMG, for symmetric positive definite
        systems; much faster and less memory than the direct solver for
        large 3D and higher order problems).  ``tol`` and ``maxiter`` apply
        to CG.
        """
        A = self.S if matrix is None else matrix
        free = self.DOFs.freeDOFs
        b = self._lifted_rhs(A, free)[free]
        Aff = A[free][:, free]
        dtype = np.result_type(self.u.dtype, b.dtype, A.dtype)
        if self.u.dtype != dtype:
            self.u = self.u.astype(dtype)
        if method == "direct":
            with direct_threads():
                self.u[free] = spla.spsolve(Aff.tocsc(), b)
        elif method == "cg":
            self.u[free] = _amg_cg(Aff, tol, maxiter)(b)
        else:
            raise ValueError("method must be 'direct' or 'cg'")
        return self.u

    def parabolic_solve(self, init, timesteps, dt, folder=None, file="step", name="T", callback=None,
                        method="direct", tol=1e-10, maxiter=5000):
        """Implicit Euler for ``M du/dt + (S + M_robin) u = b``.

        The Dirichlet values set by ``assemble`` are kept constant in time.
        ``init`` is an :class:`InitialCondition` (or its value): a constant
        (for H1 only the vertex DOFs are set, which represents a constant
        exactly in the hierarchical basis) or a full DOF vector.

        If ``folder`` is given, ``u`` is exported after every step to
        ``folder/<file><i>.vtu`` (i = 0 is the initial value).  MATLAB
        prefixed the folder with ``pwd``; here a relative folder is relative
        to the working directory anyway.  ``callback(i, t, u)`` is called
        after every step.  Returns the final ``u``.

        ``method``: ``"direct"`` (one SuperLU factorisation for all steps) or
        ``"cg"`` (CG with smoothed aggregation AMG, set up once and started
        from the previous step; for large 3D problems, whose LU factors are
        slow to compute and large).
        """
        if self.M is None:
            raise RuntimeError("parabolic_solve needs a mass matrix (has_mass=True)")
        free = self.DOFs.freeDOFs
        # Dirichlet values and the right hand side without the lifting
        # -(S+M+D+M_robin) uD that assemble subtracted
        uD = self.u.copy()
        uD[free] = 0
        bNat = self.b + self.system_matrix() @ uD

        value = getattr(init, "value", init)
        u = uD.copy()
        if np.isscalar(value):
            if self.DOFs.n2DOF is not None:
                vertex = np.zeros(u.size, dtype=bool)
                vertex[self.DOFs.n2DOF.ravel()] = True
                u[vertex & ~self.DOFs.fixed] = value
            else:
                u[free] = value
        else:
            u[free] = np.asarray(value)[free]
        self.u = u

        Mdt = self.M / dt
        A = self.S + Mdt if self.M_robin is None else self.S + Mdt + self.M_robin
        Aff = A[free][:, free]
        if method == "direct":
            with direct_threads():
                lu = spla.splu(Aff.tocsc())

            def step(rhs, x0):
                with direct_threads():
                    return lu.solve(rhs)
        elif method == "cg":
            step = _amg_cg(Aff, tol, maxiter)
        else:
            raise ValueError("method must be 'direct' or 'cg'")
        rhs_fixed = bNat - A @ uD

        def output(i):
            if folder is not None:
                self.export_vtu(f"{folder}/{file}{i}", name)
            if callback is not None:
                callback(i, i * dt, self.u)

        output(0)
        for i in range(1, timesteps + 1):
            rhs = rhs_fixed + Mdt @ self.u
            u = uD.copy()
            u[free] = step(rhs[free], self.u[free])
            self.u = u
            output(i)
        return self.u

    # -------------------------------------------------------- evaluation
    def grad_cell(self, u=None):
        """Gradient of the H1 field ``u`` at each element's centroid (Nint, dim)."""
        u = self.u if u is None else u
        g, fe = self.geometry, self.element
        c = np.full((1, g.dim), 1 / (g.dim + 1))
        dphi = fe.dphi(c)[:, 0]  # (2, dim, Ns)
        ue = np.asarray(u)[self.DOFs.el2DOF]  # (Ne, Ns)
        ref = np.empty((g.Nint, g.dim), dtype=ue.dtype)
        for v in range(2):  # per basis variant, no (Ne, dim, Ns) copy of the basis
            e = g.refTet == v
            ref[e] = ue[e] @ dphi[v].T
        return np.einsum("eij,ej->ei", g.DinvT, ref)

    def gradu(self, u=None):
        """Gradient of a nodal (P1) field at the nodes by local least squares (MATLAB ``gradu``).

        For every node a quadratic is fitted to the values at its
        ``n`` nearest nodes (2D: n = 10, 3D: n = 30, including the node
        itself) and its gradient evaluated at the node.  The fit is centred
        at the node, which gives the same polynomial as MATLAB's fit in
        absolute coordinates but is better conditioned.  Returns (Nco, dim).
        """
        from scipy.spatial import cKDTree

        g = self.geometry
        u = self.vertex_values(u) if u is None or len(u) != g.Nco else np.asarray(u)
        n = 10 if g.dim == 2 else 30
        if g.Nco < n:
            raise ValueError("mesh too coarse to compute the gradient; refine it")
        tree = cKDTree(g.co)
        grad = np.empty((g.Nco, g.dim), dtype=np.result_type(u, float))
        for s in range(0, g.Nco, 50_000):  # blocks of nodes bound the memory of the local fits
            k = slice(s, min(s + 50_000, g.Nco))
            _, idx = tree.query(g.co[k], k=n)
            d = g.co[idx] - g.co[k, None, :]  # (block, n, dim) centred coordinates
            if g.dim == 2:
                x, y = d[..., 0], d[..., 1]
                A = np.stack([np.ones_like(x), x, y, x * y, x**2, y**2], axis=-1)
            else:
                x, y, z = d[..., 0], d[..., 1], d[..., 2]
                A = np.stack([np.ones_like(x), x, y, z, x * y, x * z, y * z, x**2, y**2, z**2], axis=-1)
            grad[k] = np.einsum("nij,nj->ni", np.linalg.pinv(A)[:, 1:g.dim + 1], u[idx])
        return grad

    def vertex_values(self, u=None):
        """Values of ``u`` at the mesh vertices (H1 vertex DOFs)."""
        u = self.u if u is None else u
        return np.asarray(u)[self.DOFs.n2DOF[:, 0]]

    def export_vtu(self, path, name="u", u=None, cell_data=None):
        """Export ``u`` at the vertices (plus optional cell fields) to ``.vtu``."""
        return self.geometry.export_vtu(path, {name: self.vertex_values(u)}, cell_data)


def _amg_cg(A, tol, maxiter):
    """``solve(b, x0=None)``: CG with smoothed aggregation AMG for the SPD matrix ``A``.

    The AMG shares the finest matrix with CG (``storage="full"``): faster
    than ``"tril"`` and less memory (no copy of the finest triangle).
    """
    from .preconditioners import SmoothedAggregationAMG

    A = sps.csr_array(A)
    M = SmoothedAggregationAMG(A, storage="full").aslinearoperator()

    def solve(b, x0=None):
        with krylov_threads():
            x, info = spla.cg(A, b, x0=x0, rtol=tol, maxiter=maxiter, M=M)
        if info != 0:
            warnings.warn(f"cg did not converge (info {info})", stacklevel=3)
        return x

    return solve
