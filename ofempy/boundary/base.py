"""Boundary condition base classes (Boundary_Condition, Fixed/Natural/MixedBoundary)."""

from __future__ import annotations

import numpy as np


class BoundaryCondition:
    """A condition on the boundary ``name`` of a mesh.

    Collects the boundary's entities like the MATLAB constructors:
    ``cells`` (unique, sorted node tuples), ``nodes``, ``edges`` and, in 3D,
    ``faces`` (indices into the mesh's node, edge and face lists).
    ``index`` is the position of the boundary in ``mesh.bd``.
    """

    def __init__(self, value, boundary_name, mesh):
        self.value = value
        self.name = boundary_name
        self.index = next((i for i, b in enumerate(mesh.bd) if b.name == boundary_name), None)
        if self.index is None:
            raise KeyError(f"no boundary named {boundary_name!r}; have {[b.name for b in mesh.bd]}")
        self.cells = np.unique(np.sort(mesh.bd[self.index].cells, axis=1), axis=0)
        self.nodes = np.unique(self.cells)
        self.faces = np.zeros(0, dtype=np.int64)
        self.interiors = None
        if mesh.dim == 2:
            self.edges = np.unique(mesh.edge_index(self.cells))
        else:
            self.faces = np.unique(mesh.face_index(self.cells))
            self.edges = np.unique(mesh.fa2ed[self.faces])
        if (self.edges < 0).any() or (self.faces < 0).any():
            raise ValueError(f"boundary {boundary_name!r} has cells that are not mesh entities")

    def remove_entities(self, other):
        """Drop the nodes, edges and faces that ``other`` contains as well."""
        self.nodes = np.setdiff1d(self.nodes, other.nodes)
        self.edges = np.setdiff1d(self.edges, other.edges)
        self.faces = np.setdiff1d(self.faces, other.faces)

    def shares_entities(self, other):
        """True if both conditions act on a common node, edge or face.

        Edges and faces matter for the trace conditions of H(curl) / H(div),
        which have no node DOFs: two of them meeting along a curve would
        otherwise both set (and add up) the DOFs of the common edges.
        """
        return any(np.intersect1d(a, b).size for a, b in ((self.nodes, other.nodes), (self.edges, other.edges),
                                                           (self.faces, other.faces)))


class FixedBoundary(BoundaryCondition):
    """Essential condition: ``load_vector`` returns DOF values and fixes them."""


class NaturalBoundary(BoundaryCondition):
    """Natural condition: ``load_vector`` returns a right hand side contribution."""


class MixedBoundary(BoundaryCondition):
    """Robin type condition: right hand side plus a boundary mass matrix."""
