"""3D planar capacitor, Cubit mesh (port of planarCapacitor3DP1.m).

1 V on the left and 0 V on the right plate, relative permittivity 5 on the
left and 10 on the right side.  ``left_plate`` is the alternative boundary
data of leftPlate.m.
"""

from pathlib import Path

import numpy as np

from ofempy import Dirichlet, DOFHandler, Geometry, H1Element, Material, PhysicalProblem

HERE = Path(__file__).resolve().parent
U_1, U_2 = 1.0, 0.0      # left / right plate


def left_plate(X):
    """cos(5 pi y), an alternative potential for the left plate (leftPlate.m)."""
    return np.cos(X[:, 1] * 5 * np.pi)


def main():
    mesh = Geometry.from_inp(HERE / "PlanarCapacitor3D.inp")
    fe = H1Element(3, 1).compute_basis()
    dofs = DOFHandler(mesh)
    dofs.attach(fe)
    mesh.set_material("LeftSide", Material(epsilon=5 * Material.eps0))
    mesh.set_material("RightSide", Material(epsilon=10 * Material.eps0))

    phys = PhysicalProblem(fe, mesh, has_stiffness=True)
    phys.set_para_s("epsilon")
    phys.set_boundary_condition(Dirichlet(U_1, "LeftPlate", mesh))
    phys.set_boundary_condition(Dirichlet(U_2, "RightPlate", mesh))
    phys.attach_dof_handler(dofs)
    dofs.generate_dofs()
    phys.assemble()
    u = phys.solve()
    out = phys.export_vtu(HERE / "export" / "export", "U")
    print(f"{mesh.Nint} tetrahedra, potential in [{u.min():.3f}, {u.max():.3f}] V -> {out}")
    return phys


if __name__ == "__main__":
    main()
