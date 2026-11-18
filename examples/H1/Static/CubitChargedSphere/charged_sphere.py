"""Potential of a charged sphere, Cubit mesh (port of chargedSphere2dP1.m).

-div(eps grad u) = rho with rho = 1 inside radius 8 (part Sphere_1), u = 0 on
the outer surface ("Erde").  The field E = -grad u at the nodes (least
squares recovery, ``gradu``) is plotted against the distance from the
centre: it grows linearly inside the charge and decays like 1/r^2 outside.
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ofempy import Dirichlet, DOFHandler, Geometry, H1Element, Material, PhysicalProblem, VolumeForce

HERE = Path(__file__).resolve().parent


def charge_density(X):
    """1 inside radius 8, 0 outside (chargeDensity.m)."""
    return (np.linalg.norm(X, axis=1) <= 8).astype(float)


def main():
    t = time.time()
    mesh = Geometry.from_inp(HERE / "chargedSphere.inp")
    print(f"Loading mesh ... done t={time.time() - t:.2f}s ({mesh.Nint} tetrahedra)")

    fe = H1Element(3, 1).compute_basis()
    dofs = DOFHandler(mesh)
    dofs.attach(fe)
    mesh.set_material("Sphere_1", Material(epsilon=1.0))
    mesh.set_material("Aussenraum", Material(epsilon=1.0))
    VolumeForce(charge_density, 0, mesh)  # part 1 in MATLAB

    phys = PhysicalProblem(fe, mesh, has_stiffness=True)
    phys.set_para_s("epsilon")
    phys.set_boundary_condition(Dirichlet(0, "Erde", mesh))
    phys.attach_dof_handler(dofs)
    dofs.generate_dofs()
    phys.assemble()
    u = phys.solve()

    E = -phys.gradu(u)
    mesh.export_vtu(HERE / "export" / "sphere", {"U": u, "E": E})

    r = np.linalg.norm(mesh.co, axis=1)
    inner = np.linalg.norm(mesh.co[mesh.boundary("Inner_Surf").cells[0, 0]])
    outer = np.linalg.norm(mesh.co[mesh.boundary("Erde").cells[0, 0]])
    plt.figure()
    plt.plot(r, np.linalg.norm(E, axis=1), "m+", label="$|E|$")
    plt.legend()
    plt.xlabel("Distance")
    plt.title(f"Dimensions: inner radius = {inner:.4g}, outer radius = {outer:.4g}")
    plt.savefig(HERE / "export" / "field.png")
    plt.show()
    print(f"max |E| = {np.linalg.norm(E, axis=1).max():.3f} at r = {r[np.argmax(np.linalg.norm(E, axis=1))]:.2f}")
    return phys


if __name__ == "__main__":
    main()
