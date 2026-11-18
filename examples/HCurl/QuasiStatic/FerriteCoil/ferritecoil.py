"""Eddy currents of a coil with a ferrite core (port of ferritecoil.m).

1) Stationary current: -div(kappa grad phi) = 0 with 1 V / 0 V on the two
   ports of the coil, J = -kappa grad phi in coil and core.
2) Time harmonic vector potential: curl(nu curl A) + i omega kappa A = J
   (nu = 1/mu is stored as the material parameter ``mu`` as in oFEM),
   n x A = 0 on the ports, lowest order H(curl).

Differences to the MATLAB script: the voltage problem is solved with CG and
AMG (MATLAB: PCG with ichol), the complex system with BiCGStab and the
Hiptmair-Xu preconditioner of S + omega M (MATLAB: equilibrate + GMRES with
a Jacobi preconditioner), and H = nu B (MATLAB divided B by nu).
"""

import time
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla

from ofempy import (Dirichlet, DirichletEdge, DOFHandler, Geometry, H1Element, HCurlElement, Material,
                    PhysicalProblem, VolumeForce, tools)
from ofempy.linalg import blas_threads
from ofempy.preconditioners import HiptmairXu

HERE = Path(__file__).resolve().parent
MU0 = Material.mu0


def timed(msg):
    class T:
        def __enter__(self):
            print(msg, flush=True)
            self.t = time.time()

        def __exit__(self, *a):
            print(f"  done in {time.time() - self.t:.1f}s", flush=True)

    return T()


def solve_coil(mesh, materials, ports, conductors, omega, export_dir, pec=(), tol=1e-6):
    """Stationary current, then the eddy current problem; returns (u_voltage, A).

    ``materials`` {part: Material(kappa, mu)}, ``ports`` (upper, lower)
    boundary names, ``conductors`` the parts where J = kappa E is computed
    (zero elsewhere; the first one carries the impressed current of the
    eddy current problem), ``pec`` further boundaries with n x A = 0.
    """
    for part, m in materials.items():
        mesh.set_material(part, m)

    with timed("Setting up and solving the H1 problem."):
        fe = H1Element(3, 1).compute_basis()
        dofs = DOFHandler(mesh)
        dofs.attach(fe)
        voltage = PhysicalProblem(fe, mesh, has_stiffness=True)
        voltage.set_para_s("kappa")
        voltage.attach_dof_handler(dofs)
        voltage.set_boundary_condition(Dirichlet(1.0, ports[0], mesh))
        voltage.set_boundary_condition(Dirichlet(0.0, ports[1], mesh))
        dofs.generate_dofs()
        voltage.assemble()
        u = voltage.solve(method="cg", tol=1e-9).copy()
        E = -voltage.grad_cell(u)
        kappa = np.zeros(mesh.Nint)
        for name in conductors:
            p = mesh.parts[mesh._part_index(name)]
            kappa[p.elements] = p.material.kappa
        J = kappa[:, None] * E
        voltage.export_vtu(export_dir / "voltage", "U", u, cell_data={"E": E, "J": J})

    with timed("Setting up and assembling the H(curl) problem."):
        for b in mesh.bd:
            b.condition = None
        feNe = HCurlElement(3, 0).compute_basis()
        dofsNe = DOFHandler(mesh)
        dofsNe.attach(feNe)
        vp = PhysicalProblem(feNe, mesh, has_stiffness=True, has_mass=True)
        vp.attach_dof_handler(dofsNe)
        vp.set_para_s("mu")
        vp.set_para_m("kappa")
        for name in tuple(ports) + tuple(pec):
            vp.set_boundary_condition(DirichletEdge(0, name, mesh))
        for name in conductors:
            mesh.parts[mesh._part_index(name)].force = None
        VolumeForce(J, conductors[0], mesh)  # per element values of the whole mesh, sliced to the part
        dofsNe.generate_dofs()
        vp.assemble()

    with timed("Solving the eddy current system."):
        free = dofsNe.freeDOFs
        S, M, b = vp.S, vp.M, vp.b
        Af = (S + 1j * omega * M).tocsr()[free][:, free]
        hx = HiptmairXu.from_problem(vp, (S + omega * M).tocsr())
        it = [0]
        with blas_threads():  # one BLAS thread: idle ones slow down the sparse kernels
            x, info = spla.bicgstab(Af, b[free].astype(complex), rtol=tol, maxiter=3000,
                                    M=spla.LinearOperator(Af.shape, matvec=hx.apply, dtype=complex),
                                    callback=lambda _: it.__setitem__(0, it[0] + 1))
        print(f"  BiCGStab: {it[0]} iterations, info {info}")
        A = np.zeros(dofsNe.Nd, dtype=complex)
        A[free] = x

    _, A_rec = tools.reconstruct(vp, A, 1)
    _, B = tools.reconstruct_curl(vp, A)
    A_rec, B = A_rec[:, 0], B[:, 0]   # one point per element
    nu = np.zeros(mesh.Nint)
    for p in mesh.parts:
        nu[p.elements] = p.material.mu
    H = nu[:, None] * B
    cells = {}
    for name, v in (("A", A_rec), ("B", B), ("H", H)):
        cells[f"{name}_r"], cells[f"{name}_i"], cells[f"{name}_a"] = v.real, v.imag, np.abs(v)
    mesh.export_vtu(export_dir / "field", cell_data=cells)
    print(f"max |B| = {np.linalg.norm(np.abs(B), axis=1).max():.3e} T")
    return u, A


def main():
    with timed("Importing and setting up the mesh."):
        mesh = Geometry.from_geo(HERE / "ferritecoil.geo", 3)
        mesh.co *= 1e-3           # mm -> m
        mesh.jacobian_data()
        print(f"  {mesh.Nint} tetrahedra")
    materials = {
        "Air": Material(kappa=1.0, mu=1 / MU0),            # small conductivity to stabilise
        "Coil": Material(kappa=5.96e7, mu=1 / MU0),        # copper
        "Core": Material(kappa=1e7, mu=1 / (5000 * MU0)),  # iron
    }
    # J is computed in coil and core as in MATLAB; only the coil current drives the eddy currents
    return solve_coil(mesh, materials, ("UpperPort", "LowerPort"), ("Coil", "Core"), 2 * np.pi * 1e3, HERE / "export")


if __name__ == "__main__":
    main()
