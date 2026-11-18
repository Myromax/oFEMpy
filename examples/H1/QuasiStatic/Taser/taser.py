"""Voltage pulse in a 3D leg (port of Taser.m).

Skin, fat, muscle, blood and bone; the pulse on the left electrode, ground
on the right one; 100 steps of 1 us (CG with AMG instead of an LU
factorisation, see eqs.py).
"""

import numpy as np

from eqs import HERE, eqs_time_stepping, load, pulse, stiffness_matrices, tissue
from ofempy import Dirichlet, DOFHandler, H1Element, PhysicalProblem

POTENTIAL_RIGHT = 0.0
DT, N = 1e-6, 100


def main():
    mesh = load("leg3D", 3)
    element = H1Element(3, 1).compute_basis()
    dh = DOFHandler(mesh)
    dh.attach(element)
    for name in ("Blood", "Skin", "Muscle", "Bone", "Fat"):
        mesh.set_material(name, tissue(name))
    leg = PhysicalProblem(element, mesh, has_stiffness=True)
    leg.attach_dof_handler(dh)
    left = Dirichlet(0, "leftElectrode", mesh)
    right = Dirichlet(POTENTIAL_RIGHT, "rightElectrode", mesh)
    leg.set_boundary_condition(left)
    leg.set_boundary_condition(right)
    dh.generate_dofs()
    Sk, Se = stiffness_matrices(leg)

    iL, iR = dh.n2DOF[left.nodes, 0], dh.n2DOF[right.nodes, 0]
    uD0 = np.zeros(dh.Nd)
    uD0[iR] = POTENTIAL_RIGHT

    def dirichlet(t):
        u = uD0.copy()
        u[iL] = pulse(t)
        return u

    export = lambda i, t, u: leg.export_vtu(HERE / "exportLeg" / f"exportLeg3D{i}", "u", u)
    u = dirichlet(0)
    export(0, 0, u)
    u = eqs_time_stepping(Sk, Se, dh.freeDOFs, dirichlet, u, DT, N, export, method="cg")
    print(f"Taser: {N} steps, potential range at the end [{u.min():.3g}, {u.max():.3g}] V")
    return u


if __name__ == "__main__":
    main()
