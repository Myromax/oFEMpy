# ofempy examples

Ports of oFEM's MATLAB examples. They are not part of the `ofempy` package
(they are excluded from builds); run them with the package installed, e.g.

```sh
.venv/bin/python examples/H1/Static/Capacitor2D/capacitor_2d.py
```

Every script can be started from any folder. Output (VTK `.vtu` files for
ParaView, figures) goes to an `export*` folder next to the script; these
folders are not tracked.

The meshes are created at run time with the gmsh Python API, without
`.msh` files. Simple geometries are built in the scripts; the anatomical
Taser geometries and the CAD based coils are read from their `.geo` files
with `Geometry.from_geo` (cleaned copies of oFEM's files: without the
`Mesh`/`Save` commands). Examples marked *Cubit* read Cubit / Trelis `.inp`
meshes with `Geometry.from_inp`.

The example scripts run in the test suite with `pytest -m examples` (the
fast ones; see `tests/test_examples.py`).

The sections are sorted by finite element space and then by the kind of
time dependence: **static** (no time dependence), **quasi-static** (time
dependent, but no wave propagation) and **full wave**.

## H1 (`H1Element`)

| Example | Time | Description |
|---|---|---|
| [H1/Static/Capacitor2D](H1/Static/Capacitor2D) | static | 2D capacitor with two dielectrics; `tutorial.py` is a step by step introduction (port of `tutorial.mlx`, `# %%` cells) |
| [H1/Static/Capacitor3D](H1/Static/Capacitor3D) | static | 3D planar capacitor for several element degrees (CG with AMG; `python capacitor_3d.py 6` for degrees 1–6 as in MATLAB) |
| [H1/Static/CubitPlanarCapacitor2D](H1/Static/CubitPlanarCapacitor2D) | static | 2D planar capacitor, *Cubit* mesh |
| [H1/Static/CubitPlanarCapacitor3D](H1/Static/CubitPlanarCapacitor3D) | static | 3D planar capacitor, *Cubit* mesh |
| [H1/Static/CubitChargedSphere](H1/Static/CubitChargedSphere) | static | potential of a charged sphere, *Cubit* mesh, nodal field by `gradu` |
| [H1/Static/PlanarCapacitor](H1/Static/PlanarCapacitor) | static | planar capacitor (`planar_capacitor.py`); `main.py`: Poisson problem with Dirichlet and Neumann data and a volume force |
| [H1/Static/PlanarCapacitorCUDA](H1/Static/PlanarCapacitorCUDA) | static | planar capacitor solved with CG on the GPU via CuPy (CPU if CuPy or a device is missing) |
| [H1/QuasiStatic/Heat2D](H1/QuasiStatic/Heat2D) | quasi-static | transient heat conduction in a steel rod (`parabolic_solve`, degree 3) |
| [H1/QuasiStatic/Diffusion2D](H1/QuasiStatic/Diffusion2D) | quasi-static | transient diffusion through paper and textile with Dirichlet and Neumann boundaries |
| [H1/QuasiStatic/RobinBoundary](H1/QuasiStatic/RobinBoundary) | quasi-static | transient heat conduction with Robin boundaries in 2D (`temp_square.py`) and 3D, degree 2 (`temp_cube.py`) |
| [H1/QuasiStatic/Taser](H1/QuasiStatic/Taser) | quasi-static | electro-quasistatic voltage pulse in tissue, `div((kappa + eps d/dt) grad phi) = 0`: `taser_2d.py` (forearm), `taser_test_geo.py` (3D leg with ring electrodes), `simple_test.py` (two layers, exports E and J), `simple_2d.py` (purely capacitive), `taser.py` (3D leg); `eqs.py` holds the shared time stepping |
| [H1/QuasiStatic/EQSSolvers](H1/QuasiStatic/EQSSolvers) | quasi-static | electro-quasistatics in a layered tissue block (about 100k tetrahedra): one implicit Euler step solved with SuperLU, CG with Jacobi, oFEMpy's AMG and PyAMG, in float64, float32 and mixed precision (float32 factorisation or AMG with float64 refinement / CG), and with CuPy on the GPU if available; compares time and accuracy (new, not in oFEM) |

## H(curl) (`HCurlElement`)

| Example | Time | Description |
|---|---|---|
| [HCurl/QuasiStatic/FerriteCoil](HCurl/QuasiStatic/FerriteCoil) | quasi-static | stationary current in a coil (H1), then the time harmonic eddy current problem `S + i omega M` (BiCGStab with Hiptmair-Xu) |
| [HCurl/QuasiStatic/Coil](HCurl/QuasiStatic/Coil) | quasi-static | the same workflow for an air coil with a ferrite rod; completed version of the unfinished `Coil.m`. Needs `Coil.brep` (28 MB, not included) from oFEM |
| [HCurl/QuasiStatic/EddyCurrentPreconditioners](HCurl/QuasiStatic/EddyCurrentPreconditioners) | quasi-static | `eddy_current_sweep.py`: eddy currents in a copper wire over a frequency sweep with BiCGStab, AdditiveJacobi (sweep mode) and Hiptmair-Xu; `preconditioner_scaling.py`: iteration counts under mesh refinement; `gpu_hiptmair_xu.py`: Hiptmair-Xu on the GPU (CuPy, `ofempy.gpu`) with l1-Jacobi, Chebyshev and multicolour Gauss-Seidel smoothers vs the CPU version |
| [HCurl/FullWave/MaxwellEigenvalue2D](HCurl/FullWave/MaxwellEigenvalue2D) | full wave | eigenvalues of a 2D PEC resonator (`rect.py`), convergence study (`run_convergence.py`) |
| [HCurl/FullWave/RectangularCavity](HCurl/FullWave/RectangularCavity) | full wave | eigenvalues of a 3D cavity resonator (port of the live script `rect.mlx`, `# %%` cells) |
| [HCurl/FullWave/RectangularCavityConvergence](HCurl/FullWave/RectangularCavityConvergence) | full wave | convergence of the 3D cavity eigenvalues in mesh size and degree |

## H(div) (`HDivElement`)

| Example | Time | Description |
|---|---|---|
| [HDiv/Static/CylinderFlow](HDiv/Static/CylinderFlow) | static | potential (Darcy) flow past a cylinder, mixed formulation with an exactly divergence free velocity |
| [HDiv/QuasiStatic/CylinderTransport](HDiv/QuasiStatic/CylinderTransport) | quasi-static | pulsating flow past an off-center cylinder with conservative tracer transport, `.vtu` time series for ParaView |

## Tools

| Example | Description |
|---|---|
| [Tools/PointLocation](Tools/PointLocation) | locating points in refined 2D and 3D hypercube meshes |

## Differences to the MATLAB examples

* `Simple2D.geo`: a line with a missing brace that referred to a surface
  removed by `Coherence` is dropped (gmsh 4.15 rejects it); the mesh is
  identical to the one stored in oFEM.
* FerriteCoil / Coil: `H = nu B` (the material parameter `mu` holds the
  reluctivity; MATLAB divided by it). The linear systems use CG with AMG
  and BiCGStab with Hiptmair-Xu instead of `ichol` + PCG and GMRES with a
  Jacobi preconditioner.
* RectangularCavity uses mesh size pi/2 (100 tetrahedra, one interior node),
  as described in the live script (its `.geo` file has pi/10).
* MaxwellEigenvalue2D `rect.py` runs on the h = 3 mesh; on the coarsest
  mesh degree 0 and 1 have fewer non-gradient DOFs than LOBPCG's search
  space, so spurious zero eigenvalues appear there (as in MATLAB).
* PlanarCapacitorCUDA uses CuPy instead of `gpuArray`.
* The 3D H1 time stepping examples (RobinBoundary `temp_cube.py`, Taser
  `taser.py` and `taser_test_geo.py`) solve with CG and AMG instead of an
  LU factorisation: SciPy's SuperLU needed 30-40 s per 3D factorisation
  (`method="direct"` in `temp_square.run` / `eqs_time_stepping` restores
  it).
* Not ported: `HCurl/QuasiStatic/AirCoil` (geometry only).
