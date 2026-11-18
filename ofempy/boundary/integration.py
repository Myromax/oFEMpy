"""Integration over boundary cells with the trace of the volume basis.

Instead of a separate boundary element (``feBd`` in MATLAB), the volume
basis of the element adjacent to each boundary cell is evaluated at the
cell's quadrature points.  Basis functions that do not live on the cell
vanish there, so the result is the trace space with the correct global
DOFs and orientation for any polynomial degree, in 2D and 3D.
"""

from __future__ import annotations

import inspect
from math import factorial

import numpy as np

from ..quadrature import MAX_ORDER, gauss_simplex


class BoundaryQuadrature:
    """Geometry of the boundary cells ``cells`` (Nf, dim) of ``mesh``.

    ``elem`` (Nf,) adjacent element, ``normal`` (Nf, dim) unit normal
    pointing out of that element, ``meas`` (Nf,) length / area.
    """

    def __init__(self, mesh, cells, edges=None, faces=None, elem=None):
        self.mesh = mesh
        self.cells = np.asarray(cells)
        dim = mesh.dim
        x = mesh.co[self.cells]  # (Nf, dim, dim) vertex coordinates
        self.x0 = x[:, 0]
        self.T = (x[:, 1:] - x[:, :1]).swapaxes(1, 2)  # (Nf, dim, dim-1) tangents
        if dim == 2:
            t = self.T[:, :, 0]
            n = np.column_stack([t[:, 1], -t[:, 0]])
            if elem is None:
                ent = mesh.edge_index(self.cells) if edges is None else edges
                elem = owners(mesh.el2ed, ent)
        else:
            n = np.cross(self.T[:, :, 0], self.T[:, :, 1])
            if elem is None:
                ent = mesh.face_index(self.cells) if faces is None else faces
                elem = owners(mesh.el2fa, ent)
        self.elem = np.asarray(elem)
        norm = np.linalg.norm(n, axis=1)
        self.meas = norm / factorial(dim - 1)
        n = n / norm[:, None]
        centroid = mesh.co[mesh.el[self.elem]].mean(axis=1)
        s = np.sign(np.einsum("fd,fd->f", n, self.x0 - centroid))
        s[s == 0] = 1
        self.normal = n * s[:, None]
        # |J| of the map from the reference boundary simplex
        self.jac = norm

    def rule(self, order):
        """Quadrature: weights (Nq,), physical points (Nf, Nq, dim)."""
        w, s = gauss_simplex(self.mesh.dim - 1, order)
        X = self.x0[:, None, :] + np.einsum("fdk,qk->fqd", self.T, s)
        return w, X

    def basis(self, fe, X):
        """Volume basis of the adjacent elements at ``X`` (Nf, Nq, dim).

        Returns the values (Nf, Nq, Ns); the matching global DOFs are
        ``el2DOF[self.elem]``.
        """
        return self.reference_basis(fe.phi, X)[:, :, 0, :]

    def reference_points(self, X):
        """Reference coordinates (Nf, Nq, dim) of ``X`` in the adjacent elements."""
        g, e = self.mesh, self.elem
        return np.einsum("fji,fqj->fqi", g.DinvT[e], X - g.co[g.el[e, 0]][:, None, :])

    def reference_basis(self, fun, X):
        """``fun(l)`` (2, Nq, nc, Ns) of the adjacent elements at ``X``: (Nf, Nq, nc, Ns)."""
        nf, nq, dim = X.shape
        P = fun(self.reference_points(X).reshape(-1, dim))
        P = P.reshape((2, nf, nq) + P.shape[2:])
        variant = self.mesh.refTet[self.elem].astype(np.intp)
        return np.take_along_axis(P, variant[None, :, None, None, None], axis=0)[0]

    def evaluate(self, value, X):
        """Values of ``value`` at ``X`` (Nf, Nq, dim): constant, f(X) or f(X, n)."""
        if not callable(value):
            v = np.asarray(value)
            return np.broadcast_to(v if np.iscomplexobj(v) else v.astype(float), X.shape[:2])
        nf, nq, dim = X.shape
        pts = X.reshape(-1, dim)
        try:
            nargs = len(inspect.signature(value).parameters)
        except (TypeError, ValueError):
            nargs = 1
        if nargs >= 2:
            n = np.repeat(self.normal, nq, axis=0)
            v = value(pts, n)
        else:
            v = value(pts)
        v = np.asarray(v)
        return (v if np.iscomplexobj(v) else v.astype(float)).reshape(nf, nq)


def function_data_order(dim, order):
    """Automatic quadrature order for function data, at most the highest rule on the boundary cells.

    Function data are not integrated exactly anyway; without the bound,
    high degrees in 3D asked for triangle rules beyond order 12.
    """
    return min(order, MAX_ORDER[dim - 1])


def owners(el2x, idx):
    """One element containing each of the entities ``idx`` (adjacentElements in MATLAB)."""
    ne = el2x.shape[0]
    owner = np.full(el2x.max() + 1, -1, dtype=np.int64)
    owner[el2x.ravel()] = np.repeat(np.arange(ne), el2x.shape[1])
    res = owner[np.asarray(idx)]
    if (res < 0).any():
        raise ValueError("boundary entity without an adjacent element")
    return res
