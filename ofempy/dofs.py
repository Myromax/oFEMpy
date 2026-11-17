"""Degrees of freedom, port of ofem_v2.DOFHandler."""

from __future__ import annotations

import numpy as np

__all__ = ["DOFHandler"]

_IDX = np.int32


class DOFHandler:
    """Numbers the DOFs of the attached element on a geometry.

    The numbering is the one of DOFHandler.m (0-based): first the vertex
    DOFs, then the edge DOFs, then the face DOFs and the interior DOFs.

    * ``n2DOF`` (Nco, nodeDOFs):     ``n2DOF[n, j] = n*nodeDOFs + j``
    * ``e2DOF`` (Ned, edgeDOFs):     ``e2DOF[e, j] = off + e + j*Ned``
      (polynomial degree first, as the element basis)
    * ``f2DOF`` (Nfa, faceDOFs):     ``f2DOF[f, j] = off + f*faceDOFs + j``
    * ``i2DOF`` (Nint, interiorDOFs)
    * ``el2DOF`` (Nint, DOFsPerElement): global DOF of each local basis
      function
    """

    def __init__(self, geom):
        self.geom = geom
        self.elements = []
        self.Nd = 0
        self.n2DOF = self.e2DOF = self.f2DOF = self.i2DOF = None
        self.el2DOF = None
        self.fixed = None  # bool mask of fixed DOFs
        self.boundaryDOFs = {}

    def attach(self, elem):
        self.elements.append(elem)

    @property
    def element(self):
        return self.elements[0]

    def generate_dofs(self):
        g, fe = self.geom, self.element
        off = 0
        cols = []

        def block(n_ent, n_per):
            nonlocal off
            start = off
            off += n_ent * n_per
            return start

        if fe.nodeDOFs:
            s = block(g.Nco, fe.nodeDOFs)
            self.n2DOF = (s + np.arange(g.Nco * fe.nodeDOFs)).reshape(g.Nco, fe.nodeDOFs).astype(_IDX)
            cols.append(self.n2DOF[g.el].reshape(g.Nint, -1))
        if fe.edgeDOFs:
            s = block(g.Ned, fe.edgeDOFs)
            self.e2DOF = (s + np.arange(g.Ned)[:, None] + g.Ned * np.arange(fe.edgeDOFs)).astype(_IDX)
            # (Nint, local edge, degree) -> degree major, local edge minor
            cols.append(self.e2DOF[g.el2ed].transpose(0, 2, 1).reshape(g.Nint, -1))
        if getattr(fe, "faceDOFs", 0):
            s = block(g.Nfa, fe.faceDOFs)
            self.f2DOF = (s + np.arange(g.Nfa * fe.faceDOFs)).reshape(g.Nfa, fe.faceDOFs).astype(_IDX)
            cols.append(self.f2DOF[g.el2fa].reshape(g.Nint, -1))
        if getattr(fe, "interiorDOFs", 0):
            s = block(g.Nint, fe.interiorDOFs)
            self.i2DOF = (s + np.arange(g.Nint * fe.interiorDOFs)).reshape(g.Nint, fe.interiorDOFs).astype(_IDX)
            cols.append(self.i2DOF)
        self.el2DOF = np.ascontiguousarray(np.hstack(cols), dtype=_IDX)
        self.Nd = off
        self.fixed = np.zeros(self.Nd, dtype=bool)
        self.boundaryDOFs = {}
        return self

    @property
    def DOFs(self):
        return np.arange(self.Nd)

    @property
    def freeDOFs(self):
        return np.flatnonzero(~self.fixed)

    @property
    def fixedDOFs(self):
        return np.flatnonzero(self.fixed)

    def entity_dofs(self, nodes=None, edges=None, faces=None, interiors=None):
        """All DOFs belonging to the given mesh entities."""
        out = []
        for ids, table in ((nodes, self.n2DOF), (edges, self.e2DOF),
                           (faces, self.f2DOF), (interiors, self.i2DOF)):
            if ids is not None and len(ids) and table is not None:
                out.append(table[np.asarray(ids)].ravel())
        return np.unique(np.concatenate(out)) if out else np.zeros(0, dtype=_IDX)

    def ams_dofs(self, phys):
        """Columns of ``HCurlElement.ams`` that vanish on the Dirichlet boundary.

        Port of AMSDOFs: the nodes not on a fixed boundary, then the
        non-Whitney DOFs that are free (column ``Nco + d - Ned`` for DOF d).
        Call after ``assemble``.  Unlike AMSDOFs.m, every fixed boundary is
        excluded (AMSDOFs.m reset the edge and face lists in its loop, so
        only the last boundary's were removed) and natural boundaries are
        not.
        """
        from .boundary import FixedBoundary

        g = self.geom
        on_bd = np.zeros(g.Nco, dtype=bool)
        for b in g.bd:
            if isinstance(b.condition, FixedBoundary):
                on_bd[np.unique(b.condition.cells)] = True
        nodes = np.flatnonzero(~on_bd)
        higher = np.arange(g.Ned, self.Nd)
        higher = higher[~self.fixed[higher]]
        return np.concatenate([nodes, g.Nco + higher - g.Ned])

    def reduce_dofs(self, bc):
        """Mark the DOFs on the entities of boundary condition ``bc`` as fixed."""
        d = self.entity_dofs(bc.nodes, bc.edges, bc.faces, getattr(bc, "interiors", None))
        self.boundaryDOFs[bc.index] = d
        self.fixed[d] = True
        return d
