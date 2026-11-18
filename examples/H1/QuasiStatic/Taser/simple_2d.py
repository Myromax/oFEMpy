"""Purely capacitive two layer model (port of Simple2D.m).

Skin parameters everywhere and Sk = 0, i.e. Se du/dt = 0: first a constant
5 V on the left electrode, then the pulse; 50 steps of 10 ns each.
"""

import numpy as np
import scipy.sparse as sps

from eqs import EPS0, HERE, eqs_time_stepping, load, pulse
from ofempy import Dirichlet, DOFHandler, H1Element, Material, PhysicalProblem

POTENTIAL_RIGHT = 0.0
DT, N = 1e-8, 50


def main():
    mesh = load("Simple2D", 2)
    element = H1Element(2, 1).compute_basis()
    dofs = DOFHandler(mesh)
    dofs.attach(element)
    skin = Material(epsilon=1.13e3 * EPS0, kappa=2.73e-4)
    for p in mesh.parts:
        mesh.set_material(p.name, skin)
    arm = PhysicalProblem(element, mesh, has_stiffness=True)
    arm.attach_dof_handler(dofs)
    left = Dirichlet(0, "leftElectrode", mesh)
    right = Dirichlet(POTENTIAL_RIGHT, "rightElectrode", mesh)
    arm.set_boundary_condition(left)
    arm.set_boundary_condition(right)
    dofs.generate_dofs()
    arm.set_para_s("epsilon")
    arm.assemble()
    Se = arm.S
    Sk = sps.csr_array((dofs.Nd, dofs.Nd))

    iL, iR = dofs.n2DOF[left.nodes, 0], dofs.n2DOF[right.nodes, 0]
    uD0 = np.zeros(dofs.Nd)
    uD0[iR] = POTENTIAL_RIGHT
    results = []
    for value, name in ((lambda t: 5.0, "exportSimple2DepsilonConstPulse5"), (pulse, "exportSimple2Depsilon")):
        def dirichlet(t, value=value):
            u = uD0.copy()
            u[iL] = value(t)
            return u

        export = lambda i, t, u, name=name: arm.export_vtu(HERE / "exportLeg" / f"{name}{i}", "u", u)
        u = np.zeros(dofs.Nd)
        export(0, 0, u)
        u = eqs_time_stepping(Sk, Se, dofs.freeDOFs, dirichlet, u, DT, N, export)
        print(f"Simple2D, {name}: potential range [{u.min():.3g}, {u.max():.3g}] V")
        results.append(u)
    return results


if __name__ == "__main__":
    main()
