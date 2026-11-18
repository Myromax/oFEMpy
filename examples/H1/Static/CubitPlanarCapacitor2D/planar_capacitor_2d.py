"""2D planar capacitor, Cubit mesh (port of planarCapacitor2DP1.m).

1 V on the left and 0 V on the right plate, relative permittivity 1 on the
left and 2 on the right side (given as functions of the position, as in the
MATLAB example).  ``left_plate`` is the alternative boundary data of
leftPlate.m.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ofempy import Dirichlet, DOFHandler, Geometry, H1Element, Material, PhysicalProblem, tools

HERE = Path(__file__).resolve().parent
U_1, U_2 = 1.0, 0.0      # left / right plate
EPS1_R, EPS2_R = 1.0, 2.0


def left_plate(X):
    """cos(5 pi y), an alternative potential for the left plate (leftPlate.m)."""
    return np.cos(X[:, 1] * 5 * np.pi)


def main():
    mesh = Geometry.from_inp(HERE / "PlanarCapacitor2D.inp")
    fe = H1Element(2, 1).compute_basis()
    dofs = DOFHandler(mesh)
    dofs.attach(fe)
    eps0 = Material.eps0
    mesh.set_material("LeftSide", Material(epsilon=lambda X: np.full(len(X), EPS1_R * eps0)))
    mesh.set_material("RightSide", Material(epsilon=lambda X: np.full(len(X), EPS2_R * eps0)))

    phys = PhysicalProblem(fe, mesh, has_stiffness=True)
    phys.set_para_s("epsilon")
    phys.set_boundary_condition(Dirichlet(U_1, "LeftPlate", mesh))
    phys.set_boundary_condition(Dirichlet(U_2, "RightPlate", mesh))
    phys.attach_dof_handler(dofs)
    dofs.generate_dofs()
    phys.assemble()
    u = phys.solve()

    phys.export_vtu(HERE / "export" / "export", "U")
    tpc = tools.plot(mesh, u, "V")
    plt.triplot(mesh.co[:, 0], mesh.co[:, 1], mesh.el, color="k", lw=0.3)
    plt.savefig(HERE / "export" / "potential.png")
    plt.show()
    print(f"{mesh.Nint} triangles, potential in [{u.min():.3f}, {u.max():.3f}] V")
    return phys


if __name__ == "__main__":
    main()
