# ofempy

Python port of [oFEM](../oFEM) (`source/+ofem_v2`).

## Setup

```sh
python3 -m venv .venv
.venv/bin/pip install -e '.[test]'
.venv/bin/python -m pytest
```

The PyPI `gmsh` wheel links against `libGLU.so.1`. If `import gmsh` fails
with `libGLU.so.1: cannot open shared object file`, either install the
system package (`mesa-libGLU` on Fedora; `rpm-ostree install mesa-libGLU`
on Atomic/Bazzite), or copy a 64-bit `libGLU.so.1` next to
`.venv/lib/libgmsh.so*` (the library's runpath includes its own folder).

## Meshes straight from gmsh

```python
import gmsh
from ofempy import Geometry

gmsh.initialize()
gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)
gmsh.model.occ.synchronize()
gmsh.model.addPhysicalGroup(2, [1], name="M:Domain")
gmsh.model.addPhysicalGroup(1, [4], name="BD:left")
gmsh.model.mesh.generate(2)
mesh = Geometry.from_gmsh()     # reads the current model, no file
gmsh.finalize()

mesh = Geometry.from_msh("examples/foo.msh")   # existing files still work
```

Physical groups follow the oFEM naming: `M:` parts, `BD:` boundaries,
`ROI:`/`ROI1:`/`ROI2:` regions of interest.

## Differences to the MATLAB code

* Indices are 0-based: `el`, `ed`, `el2ed`, `fa`, `el2fa`, `fa2ed`, and
  `refTet` in {0, 1}.
* Per-element arrays have the element index first: `co` is `(Nco, dim)`,
  `DinvT`/`Dk` are `(Ne, d, d)`, `detD` is `(Ne,)`.
* Connectivity is stored as `int32`.
* `gauss_simplex(dim, order)` returns `(w, l)` with `l` of shape
  `(Nq, dim)`; in 1D `order` is the polynomial degree (as in 2D/3D), not
  the number of points.
* Element bases are evaluated at many points at once: `phi(l)` has shape
  `(2, Nq, 1, Ns)`, `dphi(l)` `(2, Nq, dim, Ns)`, the first axis being the
  `refTet` variant.

Verified against MATLAB: mesh topology, `refTet` and Jacobians on the
Diffusion2D, Capacitor3D and EddyCurrent `wire` meshes are identical; the H1
basis (2D/3D, degree 1–4, both variants) agrees to 1e-15.

## Status

| MATLAB | Python | |
|---|---|---|
| `tools/gaussSimplex.m` | `ofempy/quadrature.py` | done (orders 1–12) |
| `tools/LegPoly.m` | `ofempy/legendre.py` | done |
| `Geometry.m` (msh loading, reorderAC, edges, faces, Jacobians) | `ofempy/geometry.py` | done; `.inp`, `export_UCD`, `hypercube`, `uniform_refine` open |
| `elements/H1Element.m` (basis) | `ofempy/elements/h1.py` | basis done; assembly open |
| `DOFHandler`, `Physical_Problem`, boundaries, HCurl/HDiv, solvers, preconditioners | | open |
