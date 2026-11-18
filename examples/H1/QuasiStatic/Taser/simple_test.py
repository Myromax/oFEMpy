"""Two layer model with export of E and J (port of simpleTest.m).

Note: as in the MATLAB example the materials are swapped on purpose: the
'skin' part gets fat and the 'fat' part muscle parameters.  500 steps of
1 ms; potential, field E = -grad u and current density J = kappa E are
exported every step.
"""

import numpy as np

from eqs import HERE, eqs_time_stepping, load, pulse, stiffness_matrices, tissue
from ofempy import Dirichlet, DOFHandler, H1Element, PhysicalProblem

POTENTIAL_RIGHT = 0.0
DT, N = 1e-3, 500


def main():
    mesh = load("Simple2D", 2)
    element = H1Element(2, 1).compute_basis()
    dofs = DOFHandler(mesh)
    dofs.attach(element)
    mesh.set_material("skin", tissue("fat"))
    mesh.set_material("fat", tissue("muscle"))
    arm = PhysicalProblem(element, mesh, has_stiffness=True)
    arm.attach_dof_handler(dofs)
    left = Dirichlet(0, "leftElectrode", mesh)
    right = Dirichlet(POTENTIAL_RIGHT, "rightElectrode", mesh)
    arm.set_boundary_condition(left)
    arm.set_boundary_condition(right)
    dofs.generate_dofs()
    Sk, Se = stiffness_matrices(arm)

    kappa = np.zeros(mesh.Nint)
    for p in mesh.parts:
        kappa[p.elements] = p.material.kappa

    iL, iR = dofs.n2DOF[left.nodes, 0], dofs.n2DOF[right.nodes, 0]
    uD0 = np.zeros(dofs.Nd)
    uD0[iR] = POTENTIAL_RIGHT

    def dirichlet(t):
        u = uD0.copy()
        u[iL] = pulse(t)
        return u

    def export(i, t, u):
        E = -arm.grad_cell(u)
        arm.export_vtu(HERE / "exportTest" / f"exportCGS{i}", "u", u, cell_data={"E": E, "J": kappa[:, None] * E})

    u = dirichlet(0)
    export(0, 0, u)
    u = eqs_time_stepping(Sk, Se, dofs.freeDOFs, dirichlet, u, DT, N, export)
    print(f"simpleTest: {N} steps, potential range at the end [{u.min():.3g}, {u.max():.3g}] V")
    return u


if __name__ == "__main__":
    main()
