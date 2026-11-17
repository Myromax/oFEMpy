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
* Functions of space (materials, forces, Dirichlet data) take points as
  `(N, dim)` arrays and return `(N,)` or `(N, d, d)`.
* Method names are snake_case (`generate_dofs`, `set_para_s`,
  `set_boundary_condition`, `grad_cell`, ...).
* Fixed DOFs are a boolean mask (`DOFHandler.fixed`); `freeDOFs` is
  derived from it.
* Boundaries that share nodes: between two Dirichlet boundaries the first
  keeps them (with a warning, or `assemble(interactive=True)` to choose);
  natural and Robin boundaries never take nodes from a Dirichlet one.
* Export writes VTK `.vtu` (ParaView) instead of UCD `.inp`.
* `Neumann(value, name, mesh)` and `Robin(value, alpha, beta, name, mesh)`
  need no boundary element (`feBd`): they integrate the trace of the volume
  basis, so any degree works in 2D and 3D.  Data may be constants, `f(X)`
  or `f(X, n)` with the outer unit normal `n`.
* `Robin` uses the consistent boundary mass matrix.  MATLAB's Robin.m
  effectively lumps it (row and column indices coincide); `lumped=True`
  reproduces that.  Robin.m's 3D face/area and face-edge mismatches are not
  reproduced.
* `DirichletEdge(value, name, mesh)` (H(curl)) and `NormalTrace(name, mesh,
  value=0)` (H(div)) set the trace by an L2 projection onto the boundary
  DOFs: exact for data in the discrete trace space, any degree, 2D and 3D,
  constant or function data.  MATLAB's DirichletEdge.m is only correct for
  zero data (for a constant field it gives Whitney coefficients of the
  wrong sign and size), NormalTrace.m supports zero only.
* `HCurlElement.evaluate` / `HDivElement.evaluate` return field and
  curl / divergence at reference points of every element (MATLAB `curl`,
  `evaluate`).

## Example: the Capacitor2D example

```python
from ofempy import *

mesh = Geometry.from_msh("CapacitorExample2d.msh")
fe = H1Element(2, 1).compute_basis()
dofs = DOFHandler(mesh); dofs.attach(fe)
cap = PhysicalProblem(fe, mesh, has_stiffness=True)
cap.attach_dof_handler(dofs)
mesh.set_material("Paper", Material(epsilon=1e-4))
mesh.set_material("Glas", Material(epsilon=5e-4))
cap.set_para_s("epsilon")
cap.set_boundary_condition(Dirichlet(0, "left", mesh))
cap.set_boundary_condition(Dirichlet(5, "right", mesh))
dofs.generate_dofs()
cap.assemble()
cap.solve()
cap.export_vtu("export/2dCapacitor", "U", cell_data={"E": cap.grad_cell()})
```

## Verified against MATLAB

* Mesh topology, `refTet` and Jacobians on the Diffusion2D, Capacitor3D and
  EddyCurrent `wire` meshes are identical (up to the index shift).
* H1 basis (2D/3D, degree 1–4, both variants) agrees to 1e-15.
* `el2DOF`, free DOFs, `S`, `b`, `u` and cell gradients agree to rounding
  for Capacitor2D (P1), Capacitor3D (degree 1–3) and a degree-3 case with
  function and tensor materials, function and constant volume forces and
  function Dirichlet data.
* Neumann + time stepping (Diffusion2D, P1) and time stepping at degree 3
  (Heat2D): `S`, `M`, `b` and `u` after 10 implicit Euler steps agree to
  rounding.  Robin (tempSquare, P1): `S`, `M`, `b` agree; `M_robin` agrees
  with `lumped=True`.
* HCurl and HDiv bases (2D/3D, degree 0–3, both variants) agree to 1e-14.
  `el2DOF`, stiffness (scalar and tensor), mass (function and tensor),
  constant and function volume forces, the curl load, the velocity term and
  the free DOFs with PEC / zero normal trace agree to 1e-15 for degree 0–2
  on the rect, channel and cube_h2 example meshes.

## Performance

Unit cube, 560,380 tetrahedra, one process per run (MATLAB R2026a):

| Stage | MATLAB | Python |
|---|---|---|
| Load mesh (`load_from_msh` / `from_msh`) | 2.9 s | 1.5 s |
| DOF numbering, degree 1 / 2 | 0.02 s / 0.05 s | 0.00 s / 0.02 s |
| Assemble S + M, degree 1 (98k DOFs) | 0.7 s | 0.6 s |
| Assemble S + M, degree 2 (774k DOFs) | 5.9 s | 3.7 s |

Note: oFEM's MEX reader only reads MSH 2.2; write meshes for MATLAB with
`gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)`.

## Status

| MATLAB | Python | |
|---|---|---|
| `tools/gaussSimplex.m` | `ofempy/quadrature.py` | done (orders 1–12) |
| `tools/LegPoly.m` | `ofempy/legendre.py` | done |
| `Geometry.m` (msh loading, reorderAC, edges, faces, Jacobians) | `ofempy/geometry.py` | done; `.inp`, `hypercube`, `uniform_refine` open |
| `elements/H1Element.m` | `ofempy/elements/h1.py` | done (basis, stiffness, mass, volume force) |
| `tools/refTensorMatrices.m`, `geometryFactor.m` | `ofempy/assembly.py` | done |
| `DOFHandler.m` | `ofempy/dofs.py` | done (`AMSDOFs` open) |
| `Physical_Problem.m` | `ofempy/problem.py` | `assemble` (chunked), `solve`, `parabolic_solve`, `gradCell` done; `gradu` open |
| `boundary/Dirichlet.m` | `ofempy/boundary/dirichlet.py` | done |
| `boundary/Neumann.m`, `boundary/Robin.m` | `ofempy/boundary/natural.py` | done (any degree, 2D/3D) |
| `Initial_Condition.m` | `ofempy/problem.py` (`InitialCondition`) | done |
| `Volume_force.m`, `materials/Material.m` | `ofempy/volume_force.py`, `ofempy/materials.py` | done |
| `elements/HCurlElement.m` | `ofempy/elements/hcurl.py` | done (`AMS`, `el2edges` open) |
| `elements/HDivElement.m` | `ofempy/elements/hdiv.py` | done |
| `boundary/DirichletEdge.m`, `boundary/NormalTrace.m` | `ofempy/boundary/traces.py` | done (L2 projection) |
| `AbsorbingBoundaryCondition.m`, `WaveguideInput.m`, Nedelec variants | | open (unused by the examples) |
| solvers, preconditioners, tools (`reconstruct*`, `pointLocation`), oBEM | | open |
