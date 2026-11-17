"""Volume force (right hand side), port of Volume_force.m."""

from __future__ import annotations

import numpy as np


class VolumeForce:
    """Source term ``value`` on a part, registered with the mesh on creation.

    ``value`` is a scalar, per element values of the whole mesh (Nint,)
    (sliced to the part here, like a matrixarray value in MATLAB), per
    element values of the part, or a function ``f(X)`` of the points
    ``X`` (Ne, dim) returning (Ne,).
    """

    def __init__(self, value, part, mesh):
        idx = mesh._part_index(part)
        elements = mesh.parts[idx].elements
        if isinstance(value, np.ndarray) and value.ndim >= 1 and value.shape[0] == mesh.Nint \
                and elements.size != mesh.Nint:
            value = value[elements]
        self.value = value
        self.part = idx
        mesh.parts[idx].force = self

    def force(self, phys, pIdx):
        return phys.element.volume_force(phys, self.value, pIdx)
