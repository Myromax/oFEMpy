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
* Solvers and preconditioners (`ofempy.solvers`, `ofempy.preconditioners`)
  keep MATLAB's memory design: the system matrix and every AMG level are
  stored as `tril(A)` + `diag(A)` only.  The triangle is kept with a unit
  diagonal so that both Gauss-Seidel sweeps run in SciPy without copying it.
  Aggregation uses PyAMG's C++ `standard_aggregation` (the same greedy
  algorithm; isolated nodes are numbered last).  The AMG damping estimate
  uses a seeded random start (MATLAB: `rand`).
* SciPy has no sparse or incomplete Cholesky: `'chol'` uses CHOLMOD if
  scikit-sparse is installed, else SuperLU; `'ict'` uses ILUT (`spilu`).
  `AdditiveJacobi.gradient_correction` also offers `solver='amg'`.
* `HCurlElement.ams` marks the gradient basis functions while building the
  basis (AMS.m's stencil has the wrong size for the 2D interior functions of
  degree >= 3); `DOFHandler.ams_dofs` excludes every Dirichlet boundary
  (AMSDOFs.m only the last one's edges and faces).
* `lobpcg_mod_proj(X, S, M, n, maxit, tol, Y, dofs, YMY)` (MATLAB argument
  order without the unused `C`).  The older LOBPCG variants, `MultiLevelV`
  (unfinished) and `pcgTest` are not ported; SciPy has `lobpcg` and `cg`.
* `AbsorbingBoundaryCondition(name, mesh, factor)` adds
  `factor * int (n x u).(n x v)` for any degree in 2D/3D (MATLAB: lowest
  order on faces in the xy plane only).  `WaveguideInput(u_in, x, name,
  mesh)` interpolates the mode samples like MATLAB (mean of the 10 nearest)
  and sets them with the DirichletEdge projection (MATLAB assigned
  `value . t` to every edge DOF, wrong sign for the Whitney DOFs).
* `Geometry.from_inp(path)` reads Cubit / Trelis Abaqus files with a pure
  Python parser (no MEX); side sets become boundaries, the section
  materials are attached to the parts with the Abaqus property names.
* `Geometry.hypercube(x0, extent)` and `uniform_refine()` (red
  refinement).  uniform_refine.m splits the inner octahedron of a
  tetrahedron with one wrong child, which makes the refined 3D mesh
  non-conforming; fixed here.
* `ofempy.tools`: `reconstruct` / `reconstruct_curl` (field and curl at
  quadrature points; reconstruct.m returns the points with the barycentric
  coordinates in the wrong order, so its `X` are not where `U` is
  evaluated), `nodal_recovery` / `nodal_curl_recovery` (any HCurl / HDiv
  element), `integrate_over_roi`, `PointLocator` / `point_location`,
  `plot`, `export_points` (replaces the non-working exportAtQuad.m).
* `PhysicalProblem.gradu` fits the local quadratic centred at the node
  (same fit as MATLAB, better conditioned).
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
* `AMS` and `AMSDOFs` are identical for degree 0–2 in 2D and 3D.
* PEC cube (preconditionerScaling.m, MATLAB's right hand sides), PCG
  iterations for h = 2, 4, 6, 8: none 72/167/244/322 (MATLAB
  72/168/245/322), AdditiveJacobi 31/53/67/86 (same), HX multiplicative
  9/10/11/11 (9/10/11/10), HX additive 17/21/21/23 (same).
* Eddy current sweep (eddyCurrentSweep.m, wire mesh, 93k DOFs): magnetic
  energy and losses agree to 7 digits at 1e2 ... 1e6 Hz; HX BiCGStab
  iterations 13/14/19/21/17 (MATLAB 13/14.5/19/20.5/17).
* Maxwell eigenvalues (MaxwellEigenvalue2D, degree 0–2): identical to
  MATLAB's lobpcgModProj and to a dense eigensolver.
* `.inp` meshes (CubitPlanarCapacitor2D/3D, CubitChargedSphere): nodes,
  elements, refTet, Jacobians, parts, side sets and materials identical to
  load_from_inp.
* `gradu`: 3D identical (5e-15); 2D identical except at 3 of 669 nodes
  where the 10th nearest neighbour is a tie that the KD tree breaks
  differently.  `reconstruct` values, `reconstructCurl`, `nodalRecovery`
  and `nodalCurlRecovery` agree to 1e-15.

## Performance

Unit cube, 560,380 tetrahedra, one process per run (MATLAB R2026a):

| Stage | MATLAB | Python |
|---|---|---|
| Load mesh (`load_from_msh` / `from_msh`) | 2.9 s | 1.5 s |
| DOF numbering, degree 1 / 2 | 0.02 s / 0.05 s | 0.00 s / 0.02 s |
| Assemble S + M, degree 1 (98k DOFs) | 0.7 s | 0.6 s |
| Assemble S + M, degree 2 (774k DOFs) | 5.9 s | 3.7 s |

Hiptmair-Xu, PEC cube with lowest order H(curl), PCG on S + M to 1e-8:

| | MATLAB (941k free DOFs) | Python (976k free DOFs) |
|---|---|---|
| iterations | 11 | 11 |
| HX setup | 5.6 s | 8.8 s |
| PCG solve | 3.2 s (0.29 s/it) | 6.7 s (0.61 s/it) |

Python peaks at 3.1 GB for this run (mesh, assembly and HX).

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
| `elements/HCurlElement.m` | `ofempy/elements/hcurl.py` | done incl. `AMS` (`el2edges` open) |
| `elements/HDivElement.m` | `ofempy/elements/hdiv.py` | done |
| `boundary/DirichletEdge.m`, `boundary/NormalTrace.m` | `ofempy/boundary/traces.py` | done (L2 projection) |
| `AbsorbingBoundaryCondition.m`, `WaveguideInput.m` | `ofempy/boundary/absorbing.py` | done |
| `preconditioners/SmoothedAggregationAMG.m`, `HiptmairXu.m`, `AdditiveJacobi.m` | `ofempy/preconditioners/` | done |
| `solvers/lobpcgModProj.m` | `ofempy/solvers/lobpcg.py` | done |
| older LOBPCG variants, `MultiLevelV.m`, `pcgTest.m`, Nedelec variants | | not ported |
| `Geometry.m` `load_from_inp`, `hypercube`, `uniform_refine`, `show` | `ofempy/geometry.py`, `ofempy/io/inp.py` | done |
| `Physical_Problem.gradu` | `ofempy/problem.py` | done |
| tools `reconstruct*`, `nodal*Recovery`, `matrix*Recovery`, `integrateOverROI`, `pointLocation`, `plot` | `ofempy/tools.py` | done |
| tools `exportAtQuad` | `tools.export_points` | replaced (MATLAB version cannot run) |
| tools `shrinkMesh`, `degenTensorTet`; `HCurlElement.el2edges` | | not ported (unfinished; `el2edges` equals `volume_force` with per element values) |
| `+oBEM/System.m` | | not ported (calls the missing functions `gquts7` / `gqutm9`) |
