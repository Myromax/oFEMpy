"""Potential (Darcy) flow past a cylinder in a channel (port of cylinderFlow.m).

Mixed formulation  u + grad p = f,  div u = 0  with u in H(div) (degree
``ORDER``) and a discontinuous pressure of degree ORDER-1: the velocity is
exactly divergence free.  u.n = 0 on the walls and the cylinder (essential),
p = 0 at inlet and outlet (natural), f = (G, 0).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla
from scipy.interpolate import griddata

from channel import H as Hc, L as Lc, R, channel, divergence_matrix, eval_pressure
from ofempy import DOFHandler, HDivElement, Material, NormalTrace, PhysicalProblem, tools
from ofempy.quadrature import gauss_simplex

HERE = Path(__file__).resolve().parent
ORDER = 2   # polynomial degree of the velocity
H = 1       # mesh refinement (mesh size ~ 0.04/H)
G = 1.0     # driving pressure gradient


def solve_flow(mesh, order, G):
    """Velocity u (DOFs), pressure coefficients p and the problem."""
    mesh.set_material("Domain", Material(mass=1.0))  # inverse permeability
    fe = HDivElement(2, order).compute_basis()
    dofs = DOFHandler(mesh)
    dofs.attach(fe)
    phys = PhysicalProblem(fe, mesh, has_stiffness=False, has_mass=True)
    phys.set_para_m("mass")
    phys.set_boundary_condition(NormalTrace("Wall", mesh))
    phys.set_boundary_condition(NormalTrace("Cylinder", mesh))
    phys.attach_dof_handler(dofs)
    dofs.generate_dofs()
    phys.assemble()
    F = fe.volume_force(phys, np.array([G, 0.0]), np.arange(mesh.Nint))
    kp = max(order - 1, 0)
    B = divergence_matrix(fe, phys, kp)
    free = dofs.freeDOFs
    Bf = B[:, free]
    A = sps.block_array([[phys.M[free][:, free], -Bf.T], [-Bf, None]], format="csc")
    x = spla.spsolve(A, np.concatenate([F[free], np.zeros(B.shape[0])]))
    u = np.zeros(dofs.Nd)
    u[free] = x[: free.size]
    return u, x[free.size:], phys, kp


def main():
    mesh = channel(H)
    u, p, phys, kp = solve_flow(mesh, ORDER, G)
    fe = phys.element
    w, l = gauss_simplex(2, 2 * ORDER + 2)
    X, U, divU = fe.evaluate(phys, u, l)
    P = eval_pressure(p, kp, l, mesh.Nint) - G * X[..., 0]   # physical pressure
    absdet = np.abs(mesh.detD)
    integrate = lambda f: np.einsum("q,eq,e->", w, f, absdet)
    Q = integrate(U[..., 0]) / Lc                            # mean flow rate

    xs = np.array([0.2, 0.33])
    e, _, bary = tools.point_location(mesh, xs[None])
    us = fe.evaluate(phys, u, bary[:, 1:])[1][e[0], 0]
    print(f"H(div) order {ORDER} (velocity DOFs {phys.DOFs.freeDOFs.size}, pressure DOFs {p.size})")
    print(f"  max |div u_h| at quadrature points : {np.abs(divU).max():.2e}")
    print(f"  flow rate Q                         : {Q:.6f} (without cylinder {G * Hc:.6f})")
    print(f"  speed at ({xs[0]:.2f},{xs[1]:.2f}) / inflow speed : {np.linalg.norm(us) / (Q / Hc):.5f}")
    print(f"  pressure drop inlet -> outlet       : {P.max() - P.min():.4f} (prescribed {G * Lc:.4f})")

    # element means and plots
    Ue = 2 * np.einsum("q,eqd->ed", w, U)
    Pe = 2 * np.einsum("q,eq->e", w, P)
    cen = mesh.co[mesh.el].mean(axis=1)
    fig, ax = plt.subplots(2, 1, figsize=(11, 6))
    tpc = ax[0].tripcolor(mesh.co[:, 0], mesh.co[:, 1], mesh.el, facecolors=np.linalg.norm(Ue, axis=1))
    gx, gy = np.meshgrid(np.linspace(0, Lc, 441), np.linspace(0, Hc, 83))
    GU = griddata(cen, Ue[:, 0], (gx, gy), method="linear")
    GV = griddata(cen, Ue[:, 1], (gx, gy), method="linear")
    inside = (gx - 0.2) ** 2 + (gy - 0.2) ** 2 < R**2
    GU[inside] = np.nan
    GV[inside] = np.nan
    seeds = np.column_stack([np.full(15, 0.005), np.linspace(0.012, Hc - 0.012, 15)])
    ax[0].streamplot(gx, gy, np.nan_to_num(GU), np.nan_to_num(GV), start_points=seeds, color="k",
                     linewidth=0.75, density=10, arrowsize=0.5)
    ax[0].set_aspect("equal")
    fig.colorbar(tpc, ax=ax[0])
    ax[0].set_title("$|u_h|$ and streamlines")
    tpc = ax[1].tripcolor(mesh.co[:, 0], mesh.co[:, 1], mesh.el, facecolors=Pe)
    ax[1].set_aspect("equal")
    fig.colorbar(tpc, ax=ax[1])
    ax[1].set_title("pressure $P = p_h - G x$")
    fig.savefig(HERE / "cylinder_flow.png")
    plt.show()
    return u, p


if __name__ == "__main__":
    main()
