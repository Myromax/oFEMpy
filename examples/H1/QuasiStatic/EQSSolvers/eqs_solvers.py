"""Electro-quasistatics: linear solvers in float64, float32 and mixed precision.

div((kappa + eps d/dt) grad phi) = 0 in a layered tissue block (skin 2 mm,
fat 6 mm, muscle) with two square electrodes on the skin, 1 kV on the
first, 0 V on the second.  One implicit Euler step of dt = 1 us gives the
SPD system (S_kappa + S_eps / dt) phi = b, the matrix of every step of a
time series.  The coefficients jump by three orders of magnitude between
the layers (displacement current in the skin, conduction in the muscle).

Every solver solves the same system and is compared with a float64
reference (SuperLU, or CG with AMG to 1e-13 if --no-direct): setup and
solve time, iterations, the error of the potential and of the current into
the first electrode.  ``N-step`` is setup + N x solve, the cost of a time
series of N steps with this matrix (an estimate: in a time series CG starts
from the previous step and needs fewer iterations).

float32: SuperLU on a float32 copy (half the memory of the factors), alone
and with iterative refinement in float64; CG in float32 throughout; and
float64 CG with a float32 AMG preconditioner (mixed precision).  With CuPy
installed and a GPU present (ROCm or CUDA), CG with Jacobi runs on the GPU
in both precisions as well.

    python eqs_solvers.py [--degree 1] [--h 0.0017] [--steps 100] [--no-direct]
"""

import argparse
import time

import gmsh
import numpy as np
import pyamg
import scipy.sparse.linalg as spla

from ofempy import Dirichlet, DOFHandler, Geometry, H1Element, Material, PhysicalProblem
from ofempy.linalg import blas_threads
from ofempy.preconditioners import SmoothedAggregationAMG

EPS0 = Material.eps0
# relative permittivity and conductivity [S/m] (as in the Taser examples)
TISSUES = {"Skin": (1.13e3, 2.73e-4), "Fat": (1.63e2, 4.33e-2), "Muscle": (1.01e4, 3.52e-1)}
U0, DT = 1000.0, 1e-6                     # electrode voltage [V], time step [s]
LX, LY, LZ = 0.08, 0.04, 0.03             # block [m]
LAYERS = {"Skin": (-0.002, 0.0), "Fat": (-0.008, -0.002), "Muscle": (-LZ, -0.008)}
ELECTRODES = {"Electrode1": (0.015, 0.015), "Electrode2": (0.055, 0.015)}  # lower left corners
E = 0.01                                  # electrode edge [m]


def geometry(h):
    """Layered block with the electrode squares embedded in the skin surface (gmsh API)."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        occ = gmsh.model.occ
        vols = [(3, occ.addBox(0, 0, z0, LX, LY, z1 - z0)) for z0, z1 in LAYERS.values()]
        rects = [(2, occ.addRectangle(x, y, 0, E, E)) for x, y in ELECTRODES.values()]
        occ.fragment(vols, rects)
        occ.synchronize()
        tol = 1e-6
        for name, (z0, z1) in LAYERS.items():
            tags = [t for _, t in gmsh.model.getEntitiesInBoundingBox(-tol, -tol, z0 - tol, LX + tol, LY + tol,
                                                                          z1 + tol, 3)]
            gmsh.model.addPhysicalGroup(3, tags, name=f"M:{name}")
        for name, (x, y) in ELECTRODES.items():
            tags = [t for _, t in gmsh.model.getEntitiesInBoundingBox(x - tol, y - tol, -tol, x + E + tol,
                                                                          y + E + tol, tol, 2)]
            gmsh.model.addPhysicalGroup(2, tags, name=f"BD:{name}")
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.model.mesh.generate(3)
        return Geometry.from_gmsh()
    finally:
        gmsh.finalize()


def system(mesh, degree):
    """A = S_kappa + S_eps / dt and b on the free DOFs; the DOFs of electrode 1; the Dirichlet values."""
    fe = H1Element(3, degree).compute_basis()
    dofs = DOFHandler(mesh)
    dofs.attach(fe)
    for name, (eps_r, kappa) in TISSUES.items():
        mesh.set_material(name, Material(epsilon=eps_r * EPS0, kappa=kappa))
    phys = PhysicalProblem(fe, mesh, has_stiffness=True)
    phys.attach_dof_handler(dofs)
    phys.set_boundary_condition(Dirichlet(U0, "Electrode1", mesh))
    phys.set_boundary_condition(Dirichlet(0.0, "Electrode2", mesh))
    dofs.generate_dofs()
    phys.set_para_s("kappa")
    phys.assemble()
    Sk = phys.S
    phys.set_para_s("epsilon")
    phys.assemble()
    A = (Sk + phys.S / DT).tocsr()
    uD = phys.u.copy()  # Dirichlet values, zero on the free DOFs
    free = dofs.freeDOFs
    b = -(A @ uD)       # first step from phi = 0: Se/dt phi_old = 0
    # the vertex functions sum to one on the electrode: their reactions add up to its current
    e1 = dofs.n2DOF[mesh.boundary("Electrode1").condition.nodes, 0]
    return A, A[free][:, free].tocsr(), b[free], free, uD, e1


# ---------------------------------------------------------------- solvers
def cg(A, b, M, rtol, maxiter=20000):
    it = [0]
    with blas_threads():  # one BLAS thread: idle ones slow down the sparse kernels
        x, info = spla.cg(A, b, rtol=rtol, maxiter=maxiter, M=M, callback=lambda _: it.__setitem__(0, it[0] + 1))
    return x, it[0], info


def timed(setup, solve):
    """Run setup() then solve(state); returns x (float64), setup time, solve time, iterations."""
    t = time.perf_counter()
    state = setup()
    ts = time.perf_counter() - t
    t = time.perf_counter()
    x, its = solve(state)
    return np.asarray(x, dtype=np.float64), ts, time.perf_counter() - t, its


def jacobi(A):
    dinv = 1 / A.diagonal()
    return spla.LinearOperator(A.shape, matvec=lambda r: dinv * r, dtype=A.dtype)


def refine(A, b, solve32, tol=1e-11, maxit=10):
    """Iterative refinement: float32 solves, float64 residuals."""
    x = solve32(b.astype(np.float32)).astype(np.float64)
    nb = np.linalg.norm(b)
    for k in range(1, maxit + 1):
        r = b - A @ x
        if np.linalg.norm(r) <= tol * nb:
            return x, k - 1
        x += solve32(r.astype(np.float32))
    return x, maxit


def cpu_solvers(Aff, bf, direct_run):
    """``direct_run``: the float64 SuperLU result of the reference (None: no direct solvers)."""
    A32, b32 = Aff.astype(np.float32), bf.astype(np.float32)
    rtol64, rtol32 = 1e-10, 1e-6
    S = {}
    if direct_run is not None:
        cache = {}  # one float32 factorisation for both float32 rows

        def lu32():
            if not cache:
                t = time.perf_counter()
                cache["lu"] = spla.splu(A32.tocsc())
                cache["t"] = time.perf_counter() - t
            return cache["lu"], cache["t"]

        def f32(refined):
            lu, ts = lu32()
            t = time.perf_counter()
            x, its = refine(Aff, bf, lu.solve) if refined else (lu.solve(b32).astype(np.float64), None)
            return x, ts, time.perf_counter() - t, its

        S["SuperLU                      f64"] = lambda: direct_run
        S["SuperLU                      f32"] = lambda: f32(False)
        S["SuperLU f32 + refinement     mix"] = lambda: f32(True)
    S["CG + Jacobi                  f64"] = lambda: timed(lambda: jacobi(Aff), lambda M: cg(Aff, bf, M, rtol64)[:2])
    S["CG + Jacobi                  f32"] = lambda: timed(lambda: jacobi(A32), lambda M: cg(A32, b32, M, rtol32)[:2])
    S["CG + ofempy AMG (tril)       f64"] = lambda: timed(
        lambda: SmoothedAggregationAMG(Aff).aslinearoperator(), lambda M: cg(Aff, bf, M, rtol64)[:2])
    S["CG + ofempy AMG (full)       f64"] = lambda: timed(
        lambda: SmoothedAggregationAMG(Aff, storage="full").aslinearoperator(), lambda M: cg(Aff, bf, M, rtol64)[:2])
    S["CG + PyAMG SA                f64"] = lambda: timed(
        lambda: pyamg.smoothed_aggregation_solver(Aff).aspreconditioner(), lambda M: cg(Aff, bf, M, rtol64)[:2])
    S["CG + PyAMG SA                f32"] = lambda: timed(
        lambda: pyamg.smoothed_aggregation_solver(A32).aspreconditioner(), lambda M: cg(A32, b32, M, rtol32)[:2])

    def mixed_setup():
        M32 = pyamg.smoothed_aggregation_solver(A32).aspreconditioner()
        return spla.LinearOperator(Aff.shape, matvec=lambda r: (M32 @ r.astype(np.float32)).astype(np.float64),
                                   dtype=np.float64)

    S["CG f64 + PyAMG SA f32        mix"] = lambda: timed(mixed_setup, lambda M: cg(Aff, bf, M, rtol64)[:2])
    return S


def gpu_solvers(Aff, bf):
    """CG with Jacobi on the GPU (CuPy), if available."""
    try:
        import cupy as cp
        import cupyx.scipy.sparse as csp
        import cupyx.scipy.sparse.linalg as cspla

        if cp.cuda.runtime.getDeviceCount() == 0:
            return {}
    except Exception:  # no CuPy or no device
        return {}

    def run(dtype, rtol):
        def setup():
            A = csp.csr_matrix(Aff.astype(dtype))
            dinv = 1 / A.diagonal()
            M = cspla.LinearOperator(A.shape, matvec=lambda r: dinv * r, dtype=dtype)
            b = cp.asarray(bf.astype(dtype))
            solve_gpu(A, b, M, rtol, 2)  # compiles the kernels
            return A, b, M

        def solve(state):
            x, its = solve_gpu(*state, rtol, 20000)
            return cp.asnumpy(x), its

        return timed(setup, solve)

    def solve_gpu(A, b, M, rtol, maxiter):
        it = [0]
        cb = lambda _: it.__setitem__(0, it[0] + 1)
        try:
            x, info = cspla.cg(A, b, rtol=rtol, maxiter=maxiter, M=M, callback=cb)
        except TypeError:  # CuPy versions with SciPy's old keyword
            x, info = cspla.cg(A, b, tol=rtol, maxiter=maxiter, M=M, callback=cb)
        cp.cuda.Device().synchronize()
        return x, it[0]

    return {"GPU CuPy CG + Jacobi         f64": lambda: run(np.float64, 1e-10),
            "GPU CuPy CG + Jacobi         f32": lambda: run(np.float32, 1e-6)}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--degree", type=int, default=1)
    ap.add_argument("--h", type=float, default=0.0017, help="mesh size [m] (0.0017: about 100k tetrahedra)")
    ap.add_argument("--steps", type=int, default=100, help="N of the N-step estimate")
    ap.add_argument("--no-direct", action="store_true", help="skip SuperLU (slow for large 3D systems)")
    args = ap.parse_args()

    t = time.perf_counter()
    mesh = geometry(args.h)
    A, Aff, bf, free, uD, e1 = system(mesh, args.degree)
    print(f"{mesh.Nint} tetrahedra, degree {args.degree}: {Aff.shape[0]} unknowns, {Aff.nnz} nonzeros "
          f"(mesh and assembly {time.perf_counter() - t:.1f} s)")

    def current(x):
        """Total current into electrode 1 [A] in the first step (conduction + displacement)."""
        u = uD.copy()
        u[free] = x
        return (A @ u)[e1].sum()

    if args.no_direct:
        ref, _, _, _ = timed(lambda: SmoothedAggregationAMG(Aff, storage="full").aslinearoperator(),
                             lambda M: cg(Aff, bf, M, 1e-13)[:2])
        ref_name = "CG + AMG to 1e-13"
        direct_run = None
    else:
        direct_run = timed(lambda: spla.splu(Aff.tocsc()), lambda lu: (lu.solve(bf), None))
        ref = direct_run[0]
        ref_name = "SuperLU f64"
    I_ref, nref = current(ref), np.linalg.norm(ref)
    print(f"reference: {ref_name}; current into electrode 1: {I_ref:.6e} A; potential up to {np.abs(ref).max():.1f} V\n")

    solvers = {**cpu_solvers(Aff, bf, direct_run), **gpu_solvers(Aff, bf)}
    head = (f"{'solver':33s} {'setup':>8s} {'solve':>8s} {'its':>6s} {'rel. error':>11s} {'max |err|':>10s} "
            f"{'current err':>12s} {'residual':>9s} {f'{args.steps}-step':>9s}")
    print(head + "\n" + "-" * len(head))
    nb = np.linalg.norm(bf)
    for name, run in solvers.items():
        x, ts, tsol, its = run()
        err = x - ref
        print(f"{name:33s} {ts:7.2f}s {tsol:7.2f}s {'-' if its is None else its:>6} "
              f"{np.linalg.norm(err) / nref:11.1e} {np.abs(err).max():9.1e}V "
              f"{abs(current(x) - I_ref) / abs(I_ref):12.1e} {np.linalg.norm(bf - Aff @ x) / nb:9.1e} "
              f"{ts + args.steps * tsol:8.1f}s", flush=True)


if __name__ == "__main__":
    main()
