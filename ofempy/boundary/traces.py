"""Essential conditions on the traces of vector fields.

``DirichletEdge`` (H(curl): tangential trace) and ``NormalTrace``
(H(div): normal trace), ports of boundary/DirichletEdge.m and
boundary/NormalTrace.m.  The prescribed trace is set by the L2 projection
onto the trace of the boundary DOFs: for each boundary cell the volume
basis of the adjacent element is evaluated (Piola mapped) and

    sum_j (tr phi_j, tr phi_i)_Gamma c_j = (g, tr phi_i)_Gamma

is solved on the DOFs of the boundary entities.  This is exact for data in
the discrete trace space (e.g. constant fields) and works for any degree in
2D and 3D.
"""

from __future__ import annotations

import inspect

import numpy as np
import scipy.sparse.linalg as spla

from ..assembly import as_values, to_sparse, to_vector
from ..linalg import direct_threads
from .base import FixedBoundary
from .integration import BoundaryQuadrature, function_data_order


class _TraceBoundary(FixedBoundary):
    """Common projection machinery; subclasses define the trace."""

    ncomp = None  # number of trace components (set per dimension)

    def __init__(self, value, boundary_name, mesh, order=None):
        super().__init__(value, boundary_name, mesh)
        self.order = order
        self.quad = BoundaryQuadrature(mesh, self.cells)

    def _is_zero(self):
        return not callable(self.value) and not np.any(self.value)

    def _trace(self, phys, X):
        """Traces of the basis (Nf, Nq, nt, Ns) and of the data (Nf, Nq, nt)."""
        raise NotImplementedError

    def load_vector(self, phys):
        dofs = phys.DOFs
        u = np.zeros(dofs.Nd)
        bd = dofs.entity_dofs(edges=self.edges, faces=self.faces)
        if not self._is_zero() and bd.size:
            fe, q = phys.element, self.quad
            order = self.order
            if order is None:
                order = 2 * max(fe.degree, 1)
                if callable(self.value):
                    order = function_data_order(fe.dim, order + 2)
            w, X = q.rule(order)
            T, G = self._trace(phys, X)
            jw = w[None, :] * q.jac[:, None]  # (Nf, Nq)
            Me = np.einsum("fq,fqcs,fqct->fst", jw, T, T)
            Fe = np.einsum("fq,fqc,fqcs->fs", jw, G, T)
            el2DOF = dofs.el2DOF[q.elem]
            M = to_sparse(Me, el2DOF, dofs.Nd)
            b = to_vector(Fe, el2DOF, dofs.Nd)[bd]
            # DOFs of the cells fixed by an earlier condition (entities it shares
            # with this one, see check_boundaries) keep their values: project the rest
            known = np.flatnonzero(dofs.fixed)
            if known.size and np.any(phys.u[known]):
                b = b - M[bd][:, known] @ phys.u[known]
            u = u.astype(np.result_type(u, b))  # complex data give complex values
            with direct_threads():
                u[bd] = spla.spsolve(M[bd][:, bd].tocsc(), b)
        dofs.reduce_dofs(self)
        self.u = u
        return u

    def _data(self, X):
        """Data at ``X`` (Nf, Nq, dim): (Nf, Nq) + value shape for constants, else g(X) / g(X, n)."""
        nf, nq, dim = X.shape
        if not callable(self.value):
            val = as_values(self.value)
            return np.broadcast_to(val, (nf, nq) + val.shape)
        pts = X.reshape(-1, dim)
        try:
            nargs = len(inspect.signature(self.value).parameters)
        except (TypeError, ValueError):
            nargs = 1
        if nargs >= 2:
            v = self.value(pts, np.repeat(self.quad.normal, nq, axis=0))
        else:
            v = self.value(pts)
        v = as_values(v)
        return v.reshape((nf, nq) + v.shape[1:])


class DirichletEdge(_TraceBoundary):
    """Prescribed tangential trace ``n x u = n x g`` of an H(curl) field.

    ``value`` is a constant vector (dim,), 0, or a function ``g(X)`` /
    ``g(X, n)`` of the points (N, dim) returning (N, dim).  The DOFs of the
    boundary edges (and faces in 3D) are fixed.

    DirichletEdge.m is only correct for zero data (it summed value . t once
    per quadrature point without weights, basis or edge length); the
    projection here is exact for data in the discrete trace space.
    """

    def __init__(self, value, boundary_name, mesh, order=None):
        if not callable(value) and np.ndim(value) == 0 and value != 0:
            raise ValueError("DirichletEdge needs a vector value (or 0, or a function)")
        super().__init__(value, boundary_name, mesh, order)
        self.nodes = np.zeros(0, dtype=np.int64)

    def _trace(self, phys, X):
        T = tangential_trace(phys, self.quad, X)
        return T, tangential_part(self.quad, X, self._data(X))


def _tangents(quad, X):
    """2D: unit tangents (Nf, Nq, 2); 3D: unit normals (Nf, Nq, 3)."""
    n = np.broadcast_to(quad.normal[:, None, :], X.shape)
    if X.shape[2] == 2:
        return np.stack([-n[..., 1], n[..., 0]], axis=-1)
    return n


def tangential_trace(phys, quad, X):
    """Tangential trace of the H(curl) basis of the adjacent elements at ``X``.

    2D: ``phi . t`` (Nf, Nq, 1, Ns); 3D: ``phi - (phi . n) n`` (Nf, Nq, 3, Ns),
    whose products equal those of ``n x phi``.
    """
    g, e = phys.geometry, quad.elem
    phi = np.einsum("fij,fqjs->fqis", g.DinvT[e], quad.reference_basis(phys.element.N, X))
    v = _tangents(quad, X)
    if g.dim == 2:
        return np.einsum("fqd,fqds->fqs", v, phi)[:, :, None, :]
    return phi - v[..., None] * np.einsum("fqd,fqds->fqs", v, phi)[:, :, None, :]


def tangential_part(quad, X, data):
    """Tangential part of vector data (Nf, Nq, dim), matching :func:`tangential_trace`."""
    v = _tangents(quad, X)
    if X.shape[2] == 2:
        return np.einsum("fqd,fqd->fq", v, data)[:, :, None]
    return data - v * np.einsum("fqd,fqd->fq", v, data)[..., None]


class NormalTrace(_TraceBoundary):
    """Prescribed normal trace ``u . n = g`` of an H(div) field.

    MATLAB's ``NormalTrace(name, mesh)`` fixes it to zero; ``value`` (a
    constant or ``g(X)`` / ``g(X, n)`` returning (N,)) is an extension.
    ``n`` is the outer normal of the element adjacent to each boundary cell.
    The DOFs of the boundary edges (2D) or faces (3D) are fixed.
    """

    def __init__(self, boundary_name, mesh, value=0.0, order=None):
        super().__init__(value, boundary_name, mesh, order)
        if mesh.dim == 3:
            self.edges = np.zeros(0, dtype=np.int64)  # H(div) in 3D has face DOFs only
        self.nodes = np.zeros(0, dtype=np.int64)

    def _trace(self, phys, X):
        g, q = phys.geometry, self.quad
        e = q.elem
        phi = np.einsum("fij,fqjs->fqis", g.Dk[e], q.reference_basis(phys.element.N, X))
        phi = phi / g.detD[e][:, None, None, None]
        nn = np.broadcast_to(q.normal[:, None, :], X.shape)
        T = np.einsum("fqd,fqds->fqs", nn, phi)[:, :, None, :]
        G = np.broadcast_to(self._data(X), X.shape[:2])[:, :, None]
        return T, G
