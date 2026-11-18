"""Neumann and Robin boundary conditions (boundary/Neumann.m, boundary/Robin.m)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from ..assembly import to_sparse, to_vector
from .base import MixedBoundary, NaturalBoundary
from .integration import BoundaryQuadrature, function_data_order


def _order(fe, *values, base, order=None):
    """Quadrature order for a boundary integral.

    ``base`` if all values are constants (the integrand is then a
    polynomial of that degree), ``2p + 2`` if any value is a function: exact
    for data up to degree p + 2 (MATLAB's Neumann used p + 2 throughout;
    bounded by the highest available rule).  ``order`` overrides the choice.
    """
    if order is not None:
        return order
    if any(callable(v) for v in values):
        return function_data_order(fe.dim, 2 * fe.degree + 2)
    return base


class Neumann(NaturalBoundary):
    """Natural condition ``k du/dn = g``: adds ``int g v ds`` to the right hand side.

    ``value`` is a constant ``g``, a function ``g(X)`` of the points
    ``X`` (N, dim), or ``g(X, n)`` with the outer unit normals ``n``
    (N, dim).  Works for any degree in 2D and 3D (MATLAB: order 1 in 3D)
    and needs no boundary element.  ``order`` sets the quadrature order
    (default: exact for constants, and for function data up to degree p+2).
    """

    def __init__(self, value, boundary_name, mesh, order=None):
        super().__init__(value, boundary_name, mesh)
        self.order = order
        self.quad = BoundaryQuadrature(mesh, self.cells)

    @property
    def normalVector(self):
        return self.quad.normal

    @property
    def meas(self):
        return self.quad.meas

    def load_vector(self, phys):
        fe, q = phys.element, self.quad
        w, X = q.rule(_order(fe, self.value, base=fe.degree, order=self.order))
        P = q.basis(fe, X)
        g = q.evaluate(self.value, X)
        Fe = np.einsum("q,fq,fqi->fi", w, g, P) * q.jac[:, None]
        self.b = to_vector(Fe, phys.DOFs.el2DOF[q.elem], phys.DOFs.Nd)
        return self.b


class Robin(MixedBoundary):
    """Robin condition ``k du/dn + alpha u = beta g``.

    Adds ``int alpha u v ds`` to ``M_robin`` and ``int beta g v ds`` to the
    right hand side.  ``value`` (g), ``alpha`` and ``beta`` are constants or
    functions ``f(X)`` / ``f(X, n)`` like for :class:`Neumann`.  The argument
    order is MATLAB's ``Robin(value, alpha, beta, feBd, name, mesh)``
    without ``feBd``; ``order`` sets the quadrature order of both terms.

    Differences to Robin.m:

    * The boundary mass matrix is the consistent one.  Robin.m built it
      with equal row and column indices (``I = J``), which adds every entry
      to the diagonal, i.e. it is the row-sum lumped matrix; pass
      ``lumped=True`` to get that (meaningful for P1).
    * DOFs and areas are matched per cell for any degree (Robin.m mixed
      the order of faces and areas in 3D and mapped face edges wrongly).
    * Function values are evaluated at the quadrature points.
    """

    def __init__(self, value, alpha, beta, boundary_name, mesh, order=None, lumped=False):
        super().__init__(value, boundary_name, mesh)
        self.order = order
        self.lumped = lumped
        self.alpha = alpha
        self.beta = beta
        self.quad = BoundaryQuadrature(mesh, self.cells)

    @property
    def normalVector(self):
        return self.quad.normal

    @property
    def meas(self):
        return self.quad.meas

    def load_vector(self, phys):
        fe, q = phys.element, self.quad
        w, X = q.rule(_order(fe, self.value, self.beta, base=fe.degree, order=self.order))
        P = q.basis(fe, X)
        g = q.evaluate(self.value, X) * q.evaluate(self.beta, X)
        Fe = np.einsum("q,fq,fqi->fi", w, g, P) * q.jac[:, None]
        self.b = to_vector(Fe, phys.DOFs.el2DOF[q.elem], phys.DOFs.Nd)
        return self.b

    def assemble_mass(self, phys):
        fe, q = phys.element, self.quad
        w, X = q.rule(_order(fe, self.alpha, base=2 * fe.degree, order=self.order))
        P = q.basis(fe, X)
        a = q.evaluate(self.alpha, X)
        Me = np.einsum("q,fq,fqi,fqj->fij", w, a, P, P) * q.jac[:, None, None]
        M = to_sparse(Me, phys.DOFs.el2DOF[q.elem], phys.DOFs.Nd)
        if self.lumped:
            M = sps.diags_array(np.asarray(M.sum(axis=1)).ravel(), format="csr")
        self.M = M
        return self.M
