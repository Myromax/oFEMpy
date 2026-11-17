"""Python port of oFEM (ofem_v2).

Conventions that differ from the MATLAB version:

* all indices are 0-based (``el``, ``ed``, ``el2ed``, ``refTet``, DOFs, ...),
* per-element arrays have the element index first, e.g. ``DinvT`` has
  shape ``(Ne, d, d)`` instead of ``d x d x Ne``,
* coordinates are stored as ``co`` with shape ``(Nco, dim)``.
"""

from .geometry import Boundary, Geometry, Part
from .quadrature import gauss_simplex

__all__ = ["Boundary", "Geometry", "Part", "gauss_simplex"]
