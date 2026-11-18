"""Voltage pulse in a forearm cross section (port of Taser2D.m).

Skin, fat, muscle and bone; the pulse on the left electrode, ground on the
right one; 100 steps of 10 ns.
"""

import numpy as np

from eqs import HERE, eqs_time_stepping, load, pulse, stiffness_matrices, tissue
from ofempy import Dirichlet, DOFHandler, H1Element, PhysicalProblem

POTENTIAL_RIGHT = 0.0  # ground
DT, N = 1e-8, 100


def main():
    mesh = load("forearm2D", 2)
    element = H1Element(2, 1).compute_basis()
    dofs = DOFHandler(mesh)
    dofs.attach(element)
    for name in ("skin", "muscle", "bone", "fat"):
        mesh.set_material(name, tissue(name))
    forearm = PhysicalProblem(element, mesh, has_stiffness=True)
    forearm.attach_dof_handler(dofs)
    left = Dirichlet(0, "leftElectrode", mesh)
    right = Dirichlet(POTENTIAL_RIGHT, "rightElectrode", mesh)
    forearm.set_boundary_condition(left)
    forearm.set_boundary_condition(right)
    dofs.generate_dofs()
    Sk, Se = stiffness_matrices(forearm)

    iL, iR = dofs.n2DOF[left.nodes, 0], dofs.n2DOF[right.nodes, 0]
    uD0 = np.zeros(dofs.Nd)
    uD0[iR] = POTENTIAL_RIGHT

    def dirichlet(t):
        u = uD0.copy()
        u[iL] = pulse(t)
        return u

    export = lambda i, t, u: forearm.export_vtu(HERE / "exportLeg" / f"exportForearm2D{i}", "u", u)
    u = dirichlet(0)
    export(0, 0, u)
    u = eqs_time_stepping(Sk, Se, dofs.freeDOFs, dirichlet, u, DT, N, export)
    print(f"Taser2D: {N} steps, max potential at the end {np.abs(u).max():.3e} V")
    return u


if __name__ == "__main__":
    main()
