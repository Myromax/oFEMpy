"""Planar capacitor (port of planarCapacitor.m): 10 V / 0 V plates, paper and glass."""

import matplotlib.pyplot as plt

from geometry import planar_capacitor
from ofempy import Dirichlet, DOFHandler, H1Element, Material, PhysicalProblem

V1, V2 = 10.0, 0.0


def main():
    geom = planar_capacitor()
    elem = H1Element(2, 1).compute_basis()
    dofs = DOFHandler(geom)
    dofs.attach(elem)
    phys = PhysicalProblem(elem, geom, has_stiffness=True)
    phys.attach_dof_handler(dofs)
    geom.set_material("Paper", Material(epsilon=2 * Material.eps0))
    geom.set_material("Glas", Material(epsilon=8 * Material.eps0))
    phys.set_para_s("epsilon")
    phys.set_boundary_condition(Dirichlet(V1, "LeftPlate", geom))
    phys.set_boundary_condition(Dirichlet(V2, "RightPlate", geom))
    dofs.generate_dofs()
    phys.assemble()
    phys.solve()

    ax = plt.figure().add_subplot(projection="3d")
    surf = ax.plot_trisurf(geom.co[:, 0], geom.co[:, 1], geom.el, phys.vertex_values(), cmap="viridis")
    plt.colorbar(surf)
    plt.show()
    print(f"potential at the interface x = 0: {phys.u[abs(geom.co[:, 0]) < 1e-12].mean():.4f} V")
    return phys


if __name__ == "__main__":
    main()
