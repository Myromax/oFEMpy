"""Eddy currents in a copper wire over a frequency sweep (port of eddyCurrentSweep.m).

curl(1/mu curl A) + i omega kappa A = J0 e_z in the wire, PEC on the outer
box, lowest order H(curl), for f = 1e2 ... 1e6 Hz.  BiCGStab with
AdditiveJacobi (sweep mode: blocks of S and M extracted once, gradient
correction factorised once) and with Hiptmair-Xu built from S + omega M.
The losses approach J0^2 V_wire / (2 kappa) at high frequency.
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse.linalg as spla

from geometry import wire
from ofempy import DirichletEdge, DOFHandler, HCurlElement, Material, PhysicalProblem, VolumeForce
from ofempy.linalg import blas_threads
from ofempy.preconditioners import AdditiveJacobi, HiptmairXu

HERE = Path(__file__).resolve().parent
H = 1                                    # mesh refinement
FREQUENCIES = [1e2, 1e3, 1e4, 1e5, 1e6]  # [Hz]
J0 = 1e6                                 # impressed current density [A/m^2]
TOL = 1e-8
KAPPA_CU = 5.8e7


def bicgstab(A, b, prec):
    it = [0]
    t = time.time()
    with blas_threads():  # one BLAS thread: idle ones slow down the sparse kernels
        x, info = spla.bicgstab(A, b, rtol=TOL, maxiter=3000,
                                M=spla.LinearOperator(A.shape, matvec=prec, dtype=complex),
                                callback=lambda _: it.__setitem__(0, it[0] + 1))
    return x, it[0], time.time() - t, info


def main():
    mesh = wire(H)
    mu0 = Material.mu0
    mesh.set_material("Wire", Material(mu=1 / mu0, kappa=KAPPA_CU))
    mesh.set_material("Air", Material(mu=1 / mu0, kappa=1.0))  # regularisation
    fe = HCurlElement(3, 0).compute_basis()
    dofs = DOFHandler(mesh)
    dofs.attach(fe)
    phys = PhysicalProblem(fe, mesh, has_stiffness=True, has_mass=True)
    phys.set_para_s("mu")
    phys.set_para_m("kappa")
    phys.set_boundary_condition(DirichletEdge(0, "PEC", mesh))
    VolumeForce(np.array([0.0, 0.0, J0]), "Wire", mesh)
    phys.attach_dof_handler(dofs)
    dofs.generate_dofs()
    phys.assemble()
    S, M, b = phys.S, phys.M, phys.b
    free = dofs.freeDOFs
    iw = [p.name for p in mesh.parts].index("Wire")
    Mwire = phys.MPart[iw]
    print(f"{mesh.Nint} tetrahedra, {free.size} free DOFs")

    t = time.time()
    G = fe.ams(phys)
    aj = AdditiveJacobi(dofs, S, M)
    aj.gradient_correction(G, M, free, dofs.ams_dofs(phys), solver="ict")
    print(f"AdditiveJacobi setup (once): {time.time() - t:.1f}s\n")

    print(f"{'f [Hz]':>9} | {'AdditiveJacobi: it, time':<24} | {'HiptmairXu: setup+solve':<24} | {'diff':>9} | "
          f"{'Wm [J]':>11} {'P [W]':>11}")
    Wm, P = [], []
    Mff = M[free][:, free]
    for f in FREQUENCIES:
        omega = 2 * np.pi * f
        Af = (S + 1j * omega * M).tocsr()[free][:, free]
        aj.set_frequency(omega)
        # remove the gradient part of the right hand side
        phi = aj.gradient_solve(aj.G.T @ b[free])
        bc = b[free] - 1j * omega * (Mff @ (aj.G @ phi))
        u1, it1, t1, fl1 = bicgstab(Af, bc, aj.preconditioner)
        t = time.time()
        hx = HiptmairXu.from_problem(phys, (S + omega * M).tocsr())
        ts = time.time() - t
        u2, it2, t2, fl2 = bicgstab(Af, bc, hx.apply)
        u = np.zeros(dofs.Nd, dtype=complex)
        u[free] = u2
        Wm.append(np.real(np.conj(u) @ (S @ u)) / 4)
        P.append(omega**2 * np.real(np.conj(u) @ (Mwire @ u)) / 2)
        flag = lambda fl: " " if fl == 0 else "!"
        print(f"{f:9.0e} | {it1:6d} it {t1:6.1f}s{flag(fl1)}       | {it2:4d} it {ts:4.1f}+{t2:4.1f}s{flag(fl2)}      | "
              f"{np.linalg.norm(u1 - u2) / np.linalg.norm(u2):9.1e} | {Wm[-1]:11.4e} {P[-1]:11.4e}")

    vwire = np.abs(mesh.detD[mesh.parts[iw].elements]).sum() / 6
    print(f"\nhigh frequency limit of the losses: {J0**2 * vwire / (2 * KAPPA_CU):.4e} W "
          f"(computed at {FREQUENCIES[-1]:.0e} Hz: {P[-1]:.4e} W)")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].loglog(FREQUENCIES, Wm, "o-")
    ax[0].set(xlabel="f [Hz]", ylabel="$W_m$ [J]", title="magnetic energy")
    ax[1].loglog(FREQUENCIES, P, "o-")
    ax[1].set(xlabel="f [Hz]", ylabel="P [W]", title="eddy current losses in the wire")
    for a in ax:
        a.grid(True)
    fig.savefig(HERE / "eddy_current_sweep.png")
    plt.show()
    return Wm, P


if __name__ == "__main__":
    main()
