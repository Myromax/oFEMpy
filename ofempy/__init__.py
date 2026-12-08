"""Python port of oFEM (ofem_v2).

Conventions that differ from the MATLAB version:

* all indices are 0-based (``el``, ``ed``, ``el2ed``, ``refTet``, DOFs, ...),
* per-element arrays have the element index first, e.g. ``DinvT`` has
  shape ``(Ne, d, d)`` instead of ``d x d x Ne``,
* coordinates are stored as ``co`` with shape ``(Nco, dim)``, and
  functions of space take points as ``(N, dim)`` arrays.
"""

from .boundary import (AbsorbingBoundaryCondition, Dirichlet, DirichletEdge, Neumann, NormalTrace, Robin,
                       WaveguideInput)
from .dofs import DOFHandler
from .elements import H1Element, HCurlCondensedElement, HCurlElement, HDivElement
from .geometry import Boundary, Geometry, Part
from .materials import Material
from .problem import InitialCondition, PhysicalProblem
from .quadrature import gauss_simplex
from .volume_force import VolumeForce

__all__ = ["AbsorbingBoundaryCondition", "Boundary", "DOFHandler", "Dirichlet", "DirichletEdge", "Geometry", "H1Element",
           "HCurlCondensedElement", "HCurlElement",
           "HDivElement", "InitialCondition", "Material", "Neumann", "NormalTrace", "Part", "PhysicalProblem",
           "Robin", "VolumeForce", "WaveguideInput", "gauss_simplex"]
