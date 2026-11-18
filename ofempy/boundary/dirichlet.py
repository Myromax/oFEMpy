"""Dirichlet boundary condition, port of boundary/Dirichlet.m."""

from __future__ import annotations

import numpy as np

from .base import FixedBoundary


class Dirichlet(FixedBoundary):
    """Prescribed values on a boundary.

    ``value`` is a constant or a function ``f(X)`` of the vertex
    coordinates ``X`` (N, dim) returning (N,).  As in MATLAB, only the
    vertex DOFs get the value; all other DOFs on the boundary (edges,
    faces) are fixed to zero.  This is exact for data that is linear on
    each boundary cell, e.g. constants.
    """

    def load_vector(self, phys):
        dofs = phys.DOFs
        values = self.value
        if callable(values) and dofs.n2DOF is not None and self.nodes.size:
            values = np.asarray(values(phys.geometry.co[self.nodes])).reshape(-1)
        u = np.zeros(dofs.Nd, dtype=complex if np.iscomplexobj(values) else float)
        if dofs.n2DOF is not None and self.nodes.size:
            u[dofs.n2DOF[self.nodes, 0]] = values
        dofs.reduce_dofs(self)
        self.u = u
        return u
