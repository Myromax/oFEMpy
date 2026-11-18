"""Iteration counts of PCG for curl-curl + mass under mesh refinement (port of preconditionerScaling.m).

PEC cube, lowest order H(curl), PCG to 1e-8 on S + M without
preconditioner, with AdditiveJacobi and with Hiptmair-Xu (multiplicative
and additive cycle).
"""

import time

import numpy as np
import scipy.sparse.linalg as spla

from geometry import cube
from ofempy import DirichletEdge, DOFHandler, HCurlElement, Material, PhysicalProblem
from ofempy.linalg import blas_threads
from ofempy.preconditioners import AdditiveJacobi, HiptmairXu

ORDER = 0
HS = (2, 4, 6, 8, 10)
TOL = 1e-8


def pcg(A, b, M=None):
    it = [0]
    t = time.time()
    with blas_threads():  # one BLAS thread: idle ones slow down the sparse kernels
        _, info = spla.cg(A, b, rtol=TOL, maxiter=5000, M=M, callback=lambda _: it.__setitem__(0, it[0] + 1))
    return it[0], time.time() - t, info


def main():
    print(f"{'h':>3} {'free DOFs':>9} | {'none':>13} | {'AdditiveJacobi':>14} | {'HX mult.':>13} | {'HX add.':>13}")
    for h in HS:
        mesh = cube(h)
        mesh.set_material("Domain", Material(stiff=1.0, mass=1.0))
        fe = HCurlElement(3, ORDER).compute_basis()
        dofs = DOFHandler(mesh)
        dofs.attach(fe)
        phys = PhysicalProblem(fe, mesh, has_stiffness=True, has_mass=True)
        phys.set_para_s("stiff")
        phys.set_para_m("mass")
        phys.set_boundary_condition(DirichletEdge(0, "PEC", mesh))
        phys.attach_dof_handler(dofs)
        dofs.generate_dofs()
        phys.assemble()
        A = (phys.S + phys.M).tocsr()
        free = dofs.freeDOFs
        Af = A[free][:, free]
        b = Af @ np.random.default_rng(1).standard_normal(free.size)

        res = [pcg(Af, b)]
        t = time.time()
        aj = AdditiveJacobi(dofs, A)
        G = fe.ams(phys)
        aj.nodal_solve(G, G.T @ A @ G, free, dofs.ams_dofs(phys))
        setup = time.time() - t
        it, ts, info = pcg(Af, b, spla.LinearOperator(Af.shape, matvec=aj.preconditioner))
        res.append((it, ts + setup, info))
        for cycle in ("multiplicative", "additive"):
            t = time.time()
            hx = HiptmairXu.from_problem(phys, A, cycle=cycle)
            setup = time.time() - t
            it, ts, info = pcg(Af, b, hx.aslinearoperator())
            res.append((it, ts + setup, info))
        cells = " | ".join(f"{it:4d} it {t:5.2f}s{'' if info == 0 else '!'}" for it, t, info in res)
        print(f"{h:3d} {free.size:9d} | {cells}")


if __name__ == "__main__":
    main()
