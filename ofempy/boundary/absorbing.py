"""Absorbing boundary and waveguide port for H(curl) problems.

Ports of boundary/AbsorbingBoundaryCondition.m and boundary/WaveguideInput.m.
"""

from __future__ import annotations

import numpy as np

from ..assembly import to_sparse
from .base import MixedBoundary
from .integration import BoundaryQuadrature, function_data_order
from .traces import DirichletEdge, tangential_trace


class AbsorbingBoundaryCondition(MixedBoundary):
    """First order absorbing boundary: ``factor * int (n x u) . (n x v) ds``.

    Adds the tangential boundary mass matrix, scaled by ``factor`` (e.g.
    ``1j * k`` for the Silver-Mueller condition of ``curl curl E - k^2 E``),
    to ``M_robin``; there is no right hand side.  Any degree, 2D and 3D,
    real or complex ``factor`` (constant or ``f(X)`` / ``f(X, n)``).

    AbsorbingBoundaryCondition.m only handled lowest order elements on
    faces in the xy plane (it dropped the z coordinate and used a 2D
    Whitney element on each face); its arguments ``feBd``, ``phys`` and the
    normal ``n`` are not needed here: ``(name, mesh, factor)``.
    """

    def __init__(self, boundary_name, mesh, factor=1.0, order=None):
        super().__init__(0.0, boundary_name, mesh)
        self.factor = factor
        self.order = order
        self.nodes = np.zeros(0, dtype=np.int64)
        self.quad = BoundaryQuadrature(mesh, self.cells)

    @property
    def normalVector(self):
        return self.quad.normal

    def load_vector(self, phys):
        return np.zeros(phys.DOFs.Nd)

    def assemble_mass(self, phys):
        fe, q = phys.element, self.quad
        order = self.order
        if order is None:
            order = 2 * max(fe.degree, 1)
            if callable(self.factor):
                order = function_data_order(fe.dim, order + 2)
        w, X = q.rule(order)
        T = tangential_trace(phys, q, X)
        jw = w[None, :] * q.jac[:, None]
        if callable(self.factor):
            jw = jw * q.evaluate(self.factor, X)
        Me = np.einsum("fq,fqcs,fqct->fst", jw, T, T)
        if not callable(self.factor):
            Me = self.factor * Me
        self.M = to_sparse(Me, phys.DOFs.el2DOF[q.elem], phys.DOFs.Nd)
        return self.M


class WaveguideInput(DirichletEdge):
    """Tangential field of a waveguide mode prescribed on a port (3D).

    ``u_in`` (Np, 2) are the transverse field samples at the points
    ``x`` (Np, 2) of the port plane (MATLAB: 2 x Np arrays, transposed
    here).  As in WaveguideInput.m the field at a point is the average of
    the ``k`` nearest samples (KD tree instead of knnsearch), using the
    coordinates ``axes`` of the mesh points (default x, y: a port in a
    plane z = const); the third component is zero.

    The field is then set like :class:`DirichletEdge`, by the L2 projection
    of its tangential trace.  WaveguideInput.m assigned ``value . t`` (edge
    vector t) to every edge DOF, which for the Whitney DOFs has the wrong
    sign and leaves the higher order DOFs wrong.
    """

    def __init__(self, u_in, x, boundary_name, mesh, k=10, axes=(0, 1), order=None):
        if mesh.dim != 3:
            raise ValueError("WaveguideInput is only defined in 3D")
        from scipy.spatial import cKDTree

        u_in = np.asarray(u_in)
        u_in = u_in if np.iscomplexobj(u_in) else u_in.astype(float)  # a complex mode carries a phase
        x = np.asarray(x, dtype=float)
        if u_in.shape[0] == 2 and u_in.shape[1] != 2:
            u_in = u_in.T
        if x.shape[0] == 2 and x.shape[1] != 2:
            x = x.T
        self.u_in, self.x, self.k, self.axes = u_in, x, min(k, len(x)), tuple(axes)
        tree = cKDTree(x)
        free_axis = [a for a in range(3) if a not in self.axes][0]

        def mode(X):
            _, idx = tree.query(X[:, self.axes], k=self.k)
            idx = idx.reshape(len(X), -1)
            uv = self.u_in[idx].mean(axis=1)
            out = np.zeros((len(X), 3), dtype=self.u_in.dtype)
            out[:, self.axes[0]], out[:, self.axes[1]] = uv[:, 0], uv[:, 1]
            out[:, free_axis] = 0
            return out

        super().__init__(mode, boundary_name, mesh, order)
