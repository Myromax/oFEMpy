"""Poisson problem with Dirichlet and Neumann data and a volume force (port of Main.m).

-div(rho grad u) = 9 on the planar capacitor geometry, u = 10 on the left
plate, rho du/dn = 30 on the right plate, natural (zero flux) elsewhere.
"""

from pathlib import Path

from geometry import planar_capacitor
from ofempy import Dirichlet, DOFHandler, H1Element, Material, Neumann, PhysicalProblem, VolumeForce

HERE = Path(__file__).resolve().parent


def main():
    mesh = planar_capacitor()
    element = H1Element(2, 1).compute_basis()
    dofs = DOFHandler(mesh)
    dofs.attach(element)
    mesh.set_material("Paper", Material(rho=2.0))
    mesh.set_material("Glas", Material(rho=100.0))

    problem = PhysicalProblem(element, mesh, has_stiffness=True)
    problem.attach_dof_handler(dofs)
    problem.set_para_s("rho")
    problem.set_boundary_condition(Dirichlet(10, "LeftPlate", mesh))
    problem.set_boundary_condition(Neumann(30, "RightPlate", mesh))
    VolumeForce(9, "Paper", mesh)
    VolumeForce(9, "Glas", mesh)
    dofs.generate_dofs()
    problem.assemble()
    problem.solve()
    out = problem.export_vtu(HERE / "export" / "export", "U")
    print(f"u in [{problem.u.min():.4f}, {problem.u.max():.4f}] -> {out}")
    return problem


if __name__ == "__main__":
    main()
