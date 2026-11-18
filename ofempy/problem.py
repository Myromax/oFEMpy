"""Assembly and solution of a problem, port of ofem_v2.Physical_Problem."""

from __future__ import annotations

import warnings

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from .assembly import is_per_element
from .boundary import FixedBoundary, MixedBoundary, NaturalBoundary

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
    """

    #: elements per call of the element assembly routines; the element
    #: matrices, triplets and conversion memory exist only for one chunk
    assembly_chunk = 1_000_000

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

        Two fixed (Dirichlet) boundaries sharing nodes would add their
        values twice, so the later one loses the shared entities (or, with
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
                        ans = input(f"Boundaries {ci.name!r} and {cj.name!r} share nodes. "
                                    f"Keep [1] {ci.name} or [2] {cj.name}? ")
                        if ans.strip() in ("1", "2"):
                            keep_first = ans.strip() == "1"
                            break
                else:
                    warnings.warn(f"boundaries {ci.name!r} and {cj.name!r} share nodes; "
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
        self.S = self.M = self.D = None
        self.b = np.zeros(nd)
        self.u = np.zeros(nd)

        def add(total, part):
            return part if total is None else total + part

        for i, part in enumerate(g.parts):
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
        """``fun(self, pIdx, mat)`` in chunks of ``assembly_chunk`` elements, summed."""
        n, c = len(pIdx), self.assembly_chunk
        if n <= c:
            return fun(self, pIdx, mat)
        per_element = is_per_element(mat, n)
        A = None
        for s in range(0, n, c):
            k = slice(s, min(s + c, n))
            Ak = fun(self, pIdx[k], mat[k] if per_element else mat)
            A = Ak if A is None else A + Ak
        return A

    # ------------------------------------------------------------- solve
    def system_matrix(self):
        """``S + M + D + M_robin`` (the terms that exist)."""
        A = self.S
        for B in (self.M, self.D, self.M_robin):
            if B is not None:
                A = A + B
        return A

    def solve(self, matrix=None, method="direct", tol=1e-10, maxiter=5000):
        """Solve for the free DOFs; ``u`` keeps the Dirichlet values.

        By default only ``S`` is used, as in Physical_Problem.solve; pass
        ``matrix=phys.system_matrix()`` to include mass and Robin terms.

        ``method``: ``"direct"`` (SuperLU) or ``"cg"`` (conjugate gradients
        with smoothed aggregation AMG, for symmetric positive definite
        systems; much less memory than the direct solver for large 3D and
        higher order problems).  ``tol`` and ``maxiter`` apply to CG.
        """
        A = self.S if matrix is None else matrix
        free = self.DOFs.freeDOFs
        Aff = A[free][:, free]
        if method == "direct":
            self.u[free] = spla.spsolve(Aff.tocsc(), self.b[free])
        elif method == "cg":
            from .preconditioners import SmoothedAggregationAMG

            amg = SmoothedAggregationAMG(Aff)
            x, info = spla.cg(Aff.tocsr(), self.b[free], rtol=tol, maxiter=maxiter, M=amg.aslinearoperator())
            if info != 0:
                warnings.warn(f"cg did not converge (info {info})", stacklevel=2)
            self.u[free] = x
        else:
            raise ValueError("method must be 'direct' or 'cg'")
        return self.u

    def parabolic_solve(self, init, timesteps, dt, folder=None, file="step", name="T", callback=None):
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
        lu = spla.splu(A[free][:, free].tocsc())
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
            u[free] = lu.solve(rhs[free])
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
        ref = np.einsum("eds,es->ed", dphi[g.refTet], ue)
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
        _, idx = cKDTree(g.co).query(g.co, k=n)
        d = g.co[idx] - g.co[:, None, :]  # (Nco, n, dim) centred coordinates
        if g.dim == 2:
            x, y = d[..., 0], d[..., 1]
            A = np.stack([np.ones_like(x), x, y, x * y, x**2, y**2], axis=-1)
        else:
            x, y, z = d[..., 0], d[..., 1], d[..., 2]
            A = np.stack([np.ones_like(x), x, y, z, x * y, x * z, y * z, x**2, y**2, z**2], axis=-1)
        coef = np.einsum("nij,nj->ni", np.linalg.pinv(A), u[idx])
        return coef[:, 1:g.dim + 1]

    def vertex_values(self, u=None):
        """Values of ``u`` at the mesh vertices (H1 vertex DOFs)."""
        u = self.u if u is None else u
        return np.asarray(u)[self.DOFs.n2DOF[:, 0]]

    def export_vtu(self, path, name="u", u=None, cell_data=None):
        """Export ``u`` at the vertices (plus optional cell fields) to ``.vtu``."""
        return self.geometry.export_vtu(path, {name: self.vertex_values(u)}, cell_data)
