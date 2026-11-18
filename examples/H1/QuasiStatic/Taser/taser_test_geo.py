"""3D leg with ring electrodes (port of TaserTestGeo.m).

First the static purely resistive (kappa) and purely capacitive (epsilon)
potentials for 0 V / 5000 V on the upper / lower ring, then the pulse on
the upper ring with the lower one grounded; 100 steps of 1 ms.  The
systems are solved with CG and AMG (MATLAB: backslash / LU).
"""

import numpy as np

from eqs import HERE, eqs_time_stepping, load, pulse, tissue
from ofempy import Dirichlet, DOFHandler, H1Element, PhysicalProblem

POTENTIAL_LEFT, POTENTIAL_RIGHT = 0.0, 5000.0   # UpperCircle, LowerCircle
DT, N = 1e-3, 100


def main():
    mesh = load("leg3D", 3)
    element = H1Element(3, 1).compute_basis()
    dofs = DOFHandler(mesh)
    dofs.attach(element)
    for name in ("Blood", "Skin", "Muscle", "Bone", "Fat"):
        mesh.set_material(name, tissue(name))
    leg = PhysicalProblem(element, mesh, has_stiffness=True)
    leg.attach_dof_handler(dofs)
    upper = Dirichlet(POTENTIAL_LEFT, "UpperCircle", mesh)
    lower = Dirichlet(POTENTIAL_RIGHT, "LowerCircle", mesh)
    leg.set_boundary_condition(upper)
    leg.set_boundary_condition(lower)
    dofs.generate_dofs()

    leg.set_para_s("kappa")
    leg.assemble()
    Sk = leg.S
    u_kappa = leg.solve(method="cg").copy()      # purely resistive
    leg.set_para_s("epsilon")
    leg.assemble()
    Se = leg.S
    u_epsilon = leg.solve(method="cg").copy()    # purely capacitive
    mesh.export_vtu(HERE / "exportLeg" / "staticLeg3D",
                    {"uKappa": leg.vertex_values(u_kappa), "uEpsilon": leg.vertex_values(u_epsilon)})

    iU, iL = dofs.n2DOF[upper.nodes, 0], dofs.n2DOF[lower.nodes, 0]
    uD0 = np.zeros(dofs.Nd)
    uD0[iL] = 0.0

    def dirichlet(t):
        u = uD0.copy()
        u[iU] = pulse(t)
        return u

    export = lambda i, t, u: leg.export_vtu(HERE / "exportLeg" / f"exportLeg3D{i}", "u", u)
    u = dirichlet(0)
    export(0, 0, u)
    u = eqs_time_stepping(Sk, Se, dofs.freeDOFs, dirichlet, u, DT, N, export, method="cg")
    print(f"TaserTestGeo: {N} steps, potential range at the end [{u.min():.3g}, {u.max():.3g}] V")
    return u


if __name__ == "__main__":
    main()
