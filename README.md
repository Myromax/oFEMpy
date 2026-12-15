# ofempy

[![tests](https://github.com/Myromax/oFEMpy/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Myromax/oFEMpy/actions/workflows/tests.yml)

<https://github.com/Myromax/oFEMpy>

Python port of [oFEM](https://github.com/HSU-TET/oFEM) (`source/+ofem_v2`): H1, H(curl) and H(div)
finite elements of arbitrary degree on triangles and tetrahedra, boundary
conditions, time stepping, AMG / Hiptmair-Xu preconditioners and LOBPCG.

## Setup

```sh
python3 -m venv .venv
.venv/bin/pip install -e '.[test]'
.venv/bin/python -m pytest
```

Dependencies: numpy, scipy (>= 1.12), sympy, gmsh, pyamg, threadpoolctl;
matplotlib for plots (`pip install -e '.[plot]'`); the tests also use
meshio.

The PyPI `gmsh` wheel links against `libGLU.so.1`. If `import gmsh` fails
with `libGLU.so.1: cannot open shared object file`, either install the
system package (`mesa-libGLU` on Fedora; `rpm-ostree install mesa-libGLU`
on Atomic/Bazzite), or copy a 64-bit `libGLU.so.1` next to
`.venv/lib/libgmsh.so*` (the library's runpath includes its own folder).

## Meshes

Meshes come straight from the gmsh Python API, without writing a file:

```python
import gmsh
from ofempy import Geometry

gmsh.initialize()
gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)
gmsh.model.occ.synchronize()
gmsh.model.addPhysicalGroup(2, [1], name="M:Domain")
gmsh.model.addPhysicalGroup(1, [4], name="BD:left")
gmsh.model.mesh.generate(2)
mesh = Geometry.from_gmsh()     # reads the current model
gmsh.finalize()
```

Files work as well: `Geometry.from_msh(path)` (through gmsh) and
`Geometry.from_inp(path)` (Cubit / Trelis Abaqus files, pure Python parser:
side sets become boundaries, section materials are attached to the parts
with the Abaqus property names).  `Geometry.hypercube(x0, extent)` and
`uniform_refine()` build structured meshes.

Physical groups follow the oFEM naming: `M:` parts, `BD:` boundaries,
`ROI:`/`ROI1:`/`ROI2:` regions of interest.

oFEM's MEX reader only reads MSH 2.2 (a MSH 4.1 file makes it hang); write
meshes meant for MATLAB with `gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)`.

## Example: Capacitor2D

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

## Examples

[examples/](https://github.com/Myromax/oFEMpy/tree/main/examples) contains ports of all oFEM examples (H1,
H(curl), H(div), tools).  They are not part of the package; the fast ones
run with `pytest -m examples`.

## Differences to the MATLAB API

* Indices are 0-based: `el`, `ed`, `el2ed`, `fa`, `el2fa`, `fa2ed`, DOFs,
  and `refTet` in {0, 1}.
* Per-element arrays have the element index first: `co` is `(Nco, dim)`,
  `DinvT`/`Dk` are `(Ne, d, d)`, `detD` is `(Ne,)`; field values are
  `(Ne, Np, dim)` instead of `dim x Ne x Np`.  Connectivity is `int32`.
* Functions of space (materials, forces, boundary data) take points as
  `(N, dim)` arrays and return `(N,)`, `(N, dim)` or `(N, d, d)`; boundary
  data may also be `f(X, n)` with the outer unit normals `n`.
* Method names are snake_case (`generate_dofs`, `set_para_s`,
  `set_boundary_condition`, `grad_cell`, `ams_dofs`, ...).
* `gauss_simplex(dim, order)` returns `(w, l)` with `l` of shape
  `(Nq, dim)`; in 1D `order` is the polynomial degree (as in 2D/3D), not
  the number of points.
* Element bases are evaluated at many points at once: `phi(l)` is
  `(2, Nq, 1, Ns)`, `dphi(l)` / `N(l)` `(2, Nq, dim, Ns)`, the first axis
  being the `refTet` variant.  No precomputed element files are needed;
  the bases are built with sympy in seconds, once per element type, degree
  and dimension in a process (later `compute_basis` calls reuse them).
* Fixed DOFs are a boolean mask (`DOFHandler.fixed`); `freeDOFs` is derived
  from it.  Between two Dirichlet boundaries that share nodes (for
  `DirichletEdge` / `NormalTrace`: edges) the first one keeps them (with a
  warning, or `assemble(interactive=True)` to choose); natural and Robin
  boundaries never take nodes from a Dirichlet one.
* `PhysicalProblem.solve(matrix=...)` lifts the Dirichlet values with the
  matrix it solves (Physical_Problem lifted with `S + M + D + M_robin` but
  solved with `S`) and returns a complex `u` for complex systems.
  `solve` and `parabolic_solve` take `method="cg"` (CG with smoothed
  aggregation AMG) for large 3D and higher order problems, whose LU
  factorisation is slow (54k DOFs in 3D: 40 s).
* Boundary conditions need no boundary element (`feBd`):
  `Neumann(value, name, mesh)`, `Robin(value, alpha, beta, name, mesh,
  lumped=False)`, `AbsorbingBoundaryCondition(name, mesh, factor)`,
  `DirichletEdge(value, name, mesh)`, `NormalTrace(name, mesh, value=0)`
  (a nonzero normal trace is an extension), `WaveguideInput(u_in, x, name,
  mesh)`.
* `lobpcg_mod_proj(X, S, M, n, maxit, tol, Y, dofs, YMY)`: MATLAB argument
  order without the unused `C`.
* Export writes VTK `.vtu` (ParaView) instead of UCD `.inp`, with an own
  writer (`ofempy/io/vtu.py`): zlib level 1 instead of meshio's level 6
  gives the same file size for FE fields and writes them 1.6x faster
  (exporting every time step dominated some examples); complex fields
  become `<name>_re` / `<name>_im`.  `tools.export_points` replaces
  `exportAtQuad`.
* `PhysicalProblem.gradu` fits the local quadratic centred at the node
  (same fit as MATLAB, better conditioned).
* Solvers and preconditioners keep MATLAB's memory design by default
  (`storage="tril"`): the system matrix and every AMG level are stored as
  `tril(A)` + `diag(A)` only.  The triangle is kept with a unit diagonal,
  and both Gauss-Seidel sweeps call SuperLU's triangular solve on it
  directly (half the time of `spsolve_triangular`, which resets the
  diagonal, checks the format and converts the matrix on every call).
  `storage="full"` keeps `A` in CSR (the caller's matrix, not a copy) and
  sweeps with PyAMG's compiled Gauss-Seidel kernel, faster again; as the
  finest matrix is then shared with the Krylov solver, an AMG hierarchy
  needs less memory than with the triangle (H1 degree 2: half), while
  `HiptmairXu.from_problem` keeps a full copy of the restricted matrix.
  `solve(method="cg")` uses it.  Assembled matrices are symmetric up to
  rounding; they are used as they are (no symmetrised copy).  Complex
  vectors are preconditioned by real and imaginary part (SciPy converts a
  real sparse matrix to complex on every product with a complex vector).
* Aggregation uses PyAMG's C++ `standard_aggregation` (the same greedy
  algorithm).  Nodes without strong connections are left to the smoother,
  as in PyAMG and the SA literature; SmoothedAggregationAMG.m made each a
  one-node aggregate, which keeps the coarse grids of higher order
  matrices large (H1 degree 4: operator complexity 4.2 instead of 1.3,
  setup 13 s instead of 1.5 s, same iteration count).  The constant
  near null space candidate is smoothed by 4 symmetric Gauss-Seidel sweeps
  on every level before the tentative prolongation is built
  (`improve_candidates`, as in PyAMG; `0` is the MATLAB algorithm): with
  coefficient jumps at degree 2 (EQSSolvers example) CG needs 56 instead of
  97 iterations; P1 and the Hiptmair-Xu iteration counts are unchanged.
  The AMG damping estimate uses a seeded random start.
* SciPy has no sparse or incomplete Cholesky: `'chol'` uses CHOLMOD if
  scikit-sparse is installed, else SuperLU; `'ict'` uses ILUT (`spilu`).
  `AdditiveJacobi.gradient_correction` also offers `solver='amg'`.  The
  accurate `gradient_solve` uses PCG with AMG: PCG with the non-symmetric
  ILU stagnated at a relative residual of 1e-2 in the eddy current sweep
  (MATLAB's `ichol` is symmetric).

## Bugs found in oFEM during the port

The port turned up several bugs in the MATLAB code.  They are fixed in
oFEM (branch PagedArrays, commits 6c66ea5 and bb123ca), and both versions
now agree:

| MATLAB | Problem | Fix |
|---|---|---|
| `DirichletEdge.m` | only correct for zero data (summed `value . t` per quadrature point without weights, basis or edge length); function data rejected | L2 projection of the tangential trace (`tangentialProjection.m`) |
| `WaveguideInput.m` | same assignment, wrong sign for the Whitney DOFs | mode interpolation as before, set by the projection |
| `Robin.m` | equal row and column indices lumped the boundary mass matrix; one point per edge; areas and face edges mixed up in 3D; function values evaluated at the normal | trace integration through the adjacent elements (`traceData.m`, `traceBasis.m`); `bc.lumped = true` reproduces the old matrix |
| `AbsorbingBoundaryCondition.m` | lowest order on faces in the xy plane only | any degree and face orientation |
| `HCurlElement.AMS` | 2D interior stencil of the wrong size for degree >= 3 | correct group counts (`S G = 0`) |
| `DOFHandler.AMSDOFs` | only the last Dirichlet boundary excluded; no higher-order columns without boundary conditions | all fixed boundaries |
| `Geometry.uniform_refine` | one child of the 3D octahedron split overlaps its neighbours (non-conforming mesh) | `[5,8,6,10]` -> `[5,8,6,9]` |
| `Geometry.hypercube`, `barycentric_coordinates` | `matrixarray` coordinates broke `jacobiandata`, 3-D transpose, NaN indices: `pointLocation` could not run | double coordinates, `pagemtimes` |
| `tools/reconstruct.m`, `reconstructCurl.m` | barycentric coordinates of the returned points in the wrong order | fixed; `reconstruct2D.m` (could not run) delegates to `reconstruct` |
| `tools/matrixCurlRecovery.m` | missing `sign(detD)` | added |
| `tools/exportAtQuad.m` | undefined variables, invalid header | rewritten (UCD point cloud) |

The oFEM examples give the same results as before, except tempSquare and
tempCube, which now use the consistent Robin mass matrix.

## Verified against MATLAB

* Mesh topology, `refTet` and Jacobians on the Diffusion2D, Capacitor3D and
  EddyCurrent `wire` meshes are identical (up to the index shift); so are
  the `.inp` meshes (CubitPlanarCapacitor2D/3D, CubitChargedSphere) incl.
  parts, side sets and materials.
* H1, HCurl and HDiv bases (2D/3D, degree 0–4, both variants) agree to
  1e-14.
* H1: `el2DOF`, free DOFs, `S`, `b`, `u` and cell gradients agree to
  rounding for Capacitor2D (P1), Capacitor3D (degree 1–3) and a degree-3
  case with function and tensor materials, function and constant volume
  forces and function Dirichlet data.
* Neumann + time stepping (Diffusion2D, P1) and time stepping at degree 3
  (Heat2D): `S`, `M`, `b` and `u` after 10 implicit Euler steps agree to
  rounding.  Robin: tempSquare (P1, consistent and lumped) and tempCube
  (degree 2, 54k DOFs, 20 time steps) agree to 1e-13.
* HCurl / HDiv: `el2DOF`, stiffness (scalar and tensor), mass (function and
  tensor), constant and function volume forces, the curl load, the velocity
  term and the free DOFs agree to 1e-15 for degree 0–2 on the rect, channel
  and cube_h2 meshes; DirichletEdge with constant and function data to
  2e-15; `AMS` and `AMSDOFs` identical (also with two Dirichlet
  boundaries).
* PEC cube (preconditionerScaling.m, MATLAB's right hand sides), PCG
  iterations for h = 2, 4, 6, 8: none 72/167/244/322 (MATLAB
  72/168/245/322), AdditiveJacobi 31/53/67/86 (same), HX multiplicative
  9/10/11/11 (9/10/11/10), HX additive 17/21/21/23 (same).
* Eddy current sweep (eddyCurrentSweep.m, wire mesh, 93k DOFs): magnetic
  energy and losses agree to 7 digits at 1e2 ... 1e6 Hz; HX BiCGStab
  iterations 13/14/19/21/17 (MATLAB 13/14.5/19/20.5/17).
* Maxwell eigenvalues (MaxwellEigenvalue2D, degree 0–2): identical to
  MATLAB's lobpcgModProj and to a dense eigensolver.
* `gradu`: 3D identical (5e-15); 2D identical except at 3 of 669 nodes
  where the 10th nearest neighbour is a tie that the KD tree breaks
  differently.  `reconstruct`, `reconstructCurl`, `nodalRecovery` and
  `nodalCurlRecovery` agree to 1e-15.

## Performance

Unit cube, 560,380 tetrahedra, one process per run (MATLAB R2026a):

| Stage | MATLAB | Python |
|---|---|---|
| Load mesh (`load_from_msh` / `from_msh`) | 2.9 s | 1.5 s |
| DOF numbering, degree 1 / 2 | 0.02 s / 0.05 s | 0.00 s / 0.02 s |
| Assemble S + M, degree 1 (98k DOFs) | 0.7 s | 0.6 s |
| Assemble S + M, degree 2 (774k DOFs) | 5.9 s | 3.7 s |

Hiptmair-Xu, PEC cube with lowest order H(curl), PCG on S + M to 1e-8:

| | MATLAB (941k free DOFs) | Python (978k), `storage="tril"` | Python (978k), `storage="full"` |
|---|---|---|---|
| iterations | 11 | 11 | 11 |
| HX setup | 5.6 s | 7.4 s | 6.4 s |
| PCG solve | 3.2 s (0.29 s/it) | 2.9 s (0.27 s/it) | 2.0 s (0.18 s/it) |

(PCG inside `blas_threads()`, see below.)

Python peaks at 2.8 GB for this run (mesh, assembly and HX).  Before the
direct SuperLU calls, the real / imaginary splitting and the aggregation
change, the PCG solve took 0.34 s per iteration on a 879k DOF cube.

OpenBLAS starts one thread per core (32 here).  After every BLAS call of a
Krylov loop (vector operations, memory bound) its idle threads keep
spinning and slow down the single threaded sparse kernels (Gauss-Seidel,
CSR products).  ofempy therefore runs its own Krylov loops (`solve` and
`parabolic_solve` with `method="cg"`, `gradient_solve`, the P1 projections,
`lobpcg_mod_proj`) with one BLAS thread (threadpoolctl;
`ofempy.linalg.KRYLOV_BLAS_THREADS`, `None` switches it off).  Wrap your
own SciPy solver calls the same way, as the examples do:

```python
from ofempy.linalg import blas_threads

with blas_threads():
    x, info = spla.cg(A, b, rtol=1e-8, M=hx.aslinearoperator())
```

Without the limit (32 BLAS threads) the PCG solve above takes 3.2 s
(`"tril"`) / 2.4 s (`"full"`), CG with AMG (`storage="full"`) on the 3D
heat problem (54k DOFs) 0.41 s instead of 0.27 s, and LOBPCG for the
degree 2 cavity 4.8 s instead of 2.9 s.

## GPU (optional)

`ofempy.gpu` runs the AMG and Hiptmair-Xu cycles on a GPU with CuPy (ROCm
or CUDA; `xp=numpy` runs the same code on the CPU).  The hierarchies are
set up on the CPU and copied once; Gauss-Seidel, which updates one row
after another, is replaced by a parallel smoother: `"l1jacobi"`,
`"chebyshev"` (degree 2) or `"mcgs"` (multicolour Gauss-Seidel), in the
additive or the multiplicative cycle:

```python
hx = HiptmairXu.from_problem(phys, A)                    # CPU setup
dhx = ofempy.gpu.DeviceHiptmairXu(hx, smoother="chebyshev", cycle="multiplicative")
x, info = cupyx.scipy.sparse.linalg.cg(ofempy.gpu.device_csr(Af), b, M=dhx.aslinearoperator())
```

PEC cube, 978k free DOFs, CG to 1e-8 (Radeon RX 7900 GRE, ROCm 7.0, CuPy 14;
`examples/HCurl/QuasiStatic/EddyCurrentPreconditioners/gpu_hiptmair_xu.py`):

| preconditioner | iterations | solve | per iteration |
|---|---|---|---|
| CPU, multiplicative, Gauss-Seidel | 11 | 3.13 s | 285 ms |
| GPU, Jacobi only | 1456 | 1.35 s | 1 ms |
| GPU, additive, l1-Jacobi | 31 | 0.19 s | 6 ms |
| GPU, additive, Chebyshev | 21 | 0.19 s | 9 ms |
| GPU, additive, multicolour GS | 23 | 11.9 s | 519 ms |
| GPU, multiplicative, l1-Jacobi | 18 | 0.18 s | 10 ms |
| GPU, multiplicative, Chebyshev | 9 | 0.14 s | 15 ms |
| GPU, multiplicative, multicolour GS | 11 | 7.2 s | 651 ms |

The CPU setup (7.9 s) is shared; copying and the smoothers add 2-4 s
(multicolour GS: 22 s for the colouring).  Multicolour Gauss-Seidel has as
few iterations as Gauss-Seidel but launches small kernels for every colour
and is slow; Chebyshev in the multiplicative cycle is the best choice (22x
faster than the CPU solve).  Two pitfalls: CuPy's sparse products silently
return wrong results with 64-bit indices (`device_csr` converts to 32 bit),
and ROCm compiles every kernel at first use (about 20 s each; keep CuPy's
kernel cache between runs).

## Stochastic methods

`ofempy.stochastic` gives the distribution of a scalar model output (for
example a transfer impedance) when some inputs are random and
independent.  A method chooses the input values at which to run the
model, then turns the outputs into a distribution.  The methods were
ported from the emc_2026 studies, where they were written in MATLAB
alongside oFEM:

```python
from ofempy.stochastic import DDI, SROM, makedist

inputs = [makedist("Logistic", mu=32.4e6, sigma=2e6),   # conductivity
          makedist("Normal", mu=0.9, sigma=0.01)]       # optical coverage

ddi = DDI(inputs, 31)                    # 31 x 31 grid on mean +- 3 std
Z = [abs(model(k, K)) for k, K in ddi.samples]
x, pdf, cdf = ddi.distribution(Z)

srom = SROM(inputs, 100)                 # 100 samples with optimised probabilities
srom.optimize(10, rng=0)
Z = [abs(model(k, K)) for k, K in srom.best_samples]
x, cdf = srom.output_cdf(Z)
```

* `DDI` (direct domain integration, `DDI.m`) triangulates a tensor grid
  over the input box and integrates the joint pdf over every simplex.
  The probability of each simplex is then spread uniformly over the range
  of the outputs at its vertices.  It works with 1, 2 or 3 inputs
  (DDI.m: 2 inputs).  The samples are in the order of MATLAB's
  `ddi.co`, and the results agree with DDI.m to rounding.  The grid is
  triangulated in normalised coordinates, because inputs of very
  different size make Qhull drop most of the grid.
* `SROM` (stochastic reduced order model, `SROM.m`) draws random sample
  sets.  For each set it optimises the sample probabilities so that the
  input CDFs, the first `max_moment` moments and `E[X X^T]` match those of
  the distributions.  It keeps the best set.  SciPy's SLSQP with exact
  gradients replaces fmincon with finite differences: 10 runs with 100
  samples take about 1 s.  Three bugs in SROM.m are fixed:
  * SROM.m took the moment and correlation targets from the uniform
    plotting grid (mean +- 4 std), with the grid lines of the inputs paired
    as if they were perfectly correlated.  The targets are now the moments
    of the distributions.
  * The CDF error of each input included the other inputs' columns.
  * runSROM.m plotted `cumsum(best_props)` against the sorted outputs
    without sorting the probabilities with them.  `output_cdf` sorts both.
* `PCE` (polynomial chaos expansion, new) expands the output in Hermite
  polynomials (normal germ) or Legendre polynomials (uniform germ) of the
  inputs, up to a total degree (optionally with a hyperbolic truncation
  `q < 1`).  Inputs of any other distribution, such as logistic, are
  mapped to the germ through their CDF.  The coefficients come from
  Gauss quadrature (`method="quadrature"`, `points**dim` runs: 2 inputs at
  degree 4 need 25 runs instead of DDI's 961).  They can also come from
  least squares (`method="regression"`) on Latin hypercube samples or on
  existing runs (`samples=ddi.samples`), which also gives a leave-one-out
  error.  `mean`, `variance`, `sobol()` (first-order and total indices),
  the surrogate `pce(X)` and the sampled `distribution()` / `pdf()`
  follow.  Outputs may be complex or vectors (one column per frequency,
  say); pass `fn=np.abs` for the distribution of `|Z|`.
* `makedist(name, **params)` converts MATLAB `makedist` names and
  parameters to frozen `scipy.stats` distributions.  Every method also
  accepts SciPy distributions directly.

## Status

| MATLAB | Python |
|---|---|
| `Geometry.m` | `ofempy/geometry.py`, `ofempy/io/inp.py`, `ofempy/io/vtu.py` |
| `DOFHandler.m` | `ofempy/dofs.py` |
| `Physical_Problem.m`, `Initial_Condition.m`, `Volume_force.m`, `materials/Material.m` | `ofempy/problem.py`, `ofempy/volume_force.py`, `ofempy/materials.py` |
| `elements/H1Element.m`, `HCurlElement.m`, `HDivElement.m` | `ofempy/elements/` |
| `tools/gaussSimplex.m`, `LegPoly.m`, `refTensorMatrices.m`, `geometryFactor.m` | `ofempy/quadrature.py`, `ofempy/legendre.py`, `ofempy/assembly.py` |
| `boundary/*` | `ofempy/boundary/` |
| `preconditioners/SmoothedAggregationAMG.m`, `HiptmairXu.m`, `AdditiveJacobi.m` | `ofempy/preconditioners/` |
| `solvers/lobpcgModProj.m` | `ofempy/solvers/lobpcg.py` |
| `tools/reconstruct*`, `nodal*Recovery`, `matrix*Recovery`, `integrateOverROI`, `pointLocation`, `plot`, `exportAtQuad` | `ofempy/tools.py` |
| emc_2026 `Simulation/stochastic/DDI.m`, `SROM.m` | `ofempy/stochastic/` |

Not ported:

* `+oBEM` (a working BEM implementation lives in a separate repository).
* The older LOBPCG variants, `MultiLevelV.m` (unfinished), `pcgTest.m`
  (SciPy has `lobpcg` and `cg`), the Nedelec variants
  (`NedelecIngel*.m`, `NedelecZagl*.m`, `*_original.m`), `shrinkMesh.m`
  and `degenTensorTet.m` (unfinished), and `HCurlElement.el2edges` (equal
  to `volume_force` with per element values).

## License

MIT, see [LICENSE](https://github.com/Myromax/oFEMpy/blob/main/LICENSE).
