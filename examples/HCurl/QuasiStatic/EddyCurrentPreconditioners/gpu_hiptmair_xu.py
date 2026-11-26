"""Hiptmair-Xu on the GPU (CuPy) with parallel smoothers vs Gauss-Seidel on the CPU.

PEC unit cube, lowest order H(curl), CG to 1e-8 on S + M.  The hierarchies
are set up on the CPU once (HiptmairXu.from_problem); the device versions
(ofempy.gpu.DeviceHiptmairXu) replace Gauss-Seidel by l1-Jacobi, Chebyshev
(degree 2) or multicolour Gauss-Seidel, in the additive and the
multiplicative cycle.  Needs CuPy and a GPU (ROCm or CUDA); without them
only the CPU rows are printed.

    python gpu_hiptmair_xu.py [--h 0.0174]    (0.0174: about 1e6 free DOFs)
"""

import argparse
import time

import gmsh
import numpy as np
import scipy.sparse.linalg as spla

from ofempy import DirichletEdge, DOFHandler, Geometry, HCurlElement, Material, PhysicalProblem
from ofempy.linalg import blas_threads
from ofempy.preconditioners import HiptmairXu

TOL = 1e-8


def cube(h):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.model.occ.addBox(0, 0, 0, 1, 1, 1)
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.model.addPhysicalGroup(3, [1], name="M:Domain")
        gmsh.model.addPhysicalGroup(2, [t for _, t in gmsh.model.getEntities(2)], name="BD:PEC")
        gmsh.model.mesh.generate(3)
        return Geometry.from_gmsh()
    finally:
        gmsh.finalize()


def problem(mesh):
    fe = HCurlElement(3, 0).compute_basis()
    dofs = DOFHandler(mesh)
    dofs.attach(fe)
    mesh.set_material("Domain", Material(stiff=1.0, mass=1.0))
    ph = PhysicalProblem(fe, mesh, True, True)
    ph.set_para_s("stiff")
    ph.set_para_m("mass")
    ph.set_boundary_condition(DirichletEdge(0, "PEC", mesh))
    ph.attach_dof_handler(dofs)
    dofs.generate_dofs()
    ph.assemble()
    return ph


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--h", type=float, default=0.0174)
    args = ap.parse_args()
    ph = problem(cube(args.h))
    A = (ph.S + ph.M).tocsr()
    f = ph.DOFs.freeDOFs
    Af = A[f][:, f].tocsr()
    b = Af @ np.random.default_rng(1).standard_normal(f.size)
    print(f"{ph.geometry.Nint} tetrahedra, {f.size} free DOFs, {Af.nnz} nonzeros\n")
    head = f"{'preconditioner':42s} {'setup':>7s} {'its':>5s} {'solve':>8s} {'per it':>8s} {'residual':>9s}"
    print(head + "\n" + "-" * len(head))

    def row(name, setup, its, t, x):
        res = np.linalg.norm(b - Af @ x) / np.linalg.norm(b)
        print(f"{name:42s} {setup:6.1f}s {its:5d} {t:7.2f}s {t / max(its, 1) * 1e3:6.0f}ms {res:9.1e}", flush=True)

    t = time.perf_counter()
    hx = HiptmairXu.from_problem(ph, A)  # CPU setup, shared by the device versions
    t_hx = time.perf_counter() - t
    it = [0]
    t = time.perf_counter()
    with blas_threads():
        x, _ = spla.cg(Af, b, rtol=TOL, maxiter=2000, M=hx.aslinearoperator(),
                       callback=lambda _: it.__setitem__(0, it[0] + 1))
    row("CPU: multiplicative, Gauss-Seidel", t_hx, it[0], time.perf_counter() - t, x)

    try:
        import cupy as cp
        import cupyx.scipy.sparse.linalg as cla

        if cp.cuda.runtime.getDeviceCount() == 0:
            raise RuntimeError("no GPU")
    except Exception as e:  # no CuPy or no device
        print(f"\nno GPU rows ({e})")
        return
    from ofempy.gpu import DeviceHiptmairXu, device_csr

    A_d, b_d = device_csr(Af), cp.asarray(b)  # 32-bit indices: CuPy is wrong with 64-bit ones

    def gpu_cg(M):
        it = [0]
        kw = dict(maxiter=5000, M=M, callback=lambda _: it.__setitem__(0, it[0] + 1))
        try:
            x, info = cla.cg(A_d, b_d, rtol=TOL, **kw)
        except TypeError:  # CuPy versions with SciPy's old keyword
            x, info = cla.cg(A_d, b_d, tol=TOL, **kw)
        cp.cuda.Device().synchronize()
        return x, it[0]

    dinv = 1 / A_d.diagonal()
    jac = cla.LinearOperator(A_d.shape, matvec=lambda r: dinv * r, dtype=np.float64)
    gpu_cg(jac)  # compiles the kernels
    t = time.perf_counter()
    x, its = gpu_cg(jac)
    row("GPU: Jacobi only", 0.0, its, time.perf_counter() - t, cp.asnumpy(x))

    for cycle in ("additive", "multiplicative"):
        for smoother in ("l1jacobi", "chebyshev", "mcgs"):
            t = time.perf_counter()
            dhx = DeviceHiptmairXu(hx, smoother, cycle)
            M = dhx.aslinearoperator()
            cp.cuda.Device().synchronize()
            t_setup = time.perf_counter() - t
            M.matvec(b_d)  # compiles the kernels
            cp.cuda.Device().synchronize()
            t = time.perf_counter()
            x, its = gpu_cg(M)
            row(f"GPU: {cycle}, {smoother}", t_hx + t_setup, its, time.perf_counter() - t, cp.asnumpy(x))


if __name__ == "__main__":
    main()
