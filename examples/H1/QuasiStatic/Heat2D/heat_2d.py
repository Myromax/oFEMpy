"""Transient heat conduction in a steel rod (port of HeatExample2d.m).

c du/dt - div(lambda grad u) = 0 with degree 3 elements, 400 K at the left
end (HighTemp), insulated elsewhere, initial temperature 280 K; 100 implicit
Euler steps of 1 s.
"""

from pathlib import Path

import gmsh

from ofempy import Dirichlet, DOFHandler, Geometry, H1Element, InitialCondition, Material, PhysicalProblem

HERE = Path(__file__).resolve().parent


def geometry(length=1.0, height=0.1, lc=0.02):
    """Rectangle (geometry/HeatExample2d.geo): HighTemp at x = 0, LowTemp at x = length."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        occ = gmsh.model.occ
        rect = occ.addRectangle(0, 0, 0, length, height)
        occ.synchronize()
        e = 1e-6
        box = lambda x0, x1, y0, y1: [t for _, t in gmsh.model.getEntitiesInBoundingBox(
            x0 - e, y0 - e, -e, x1 + e, y1 + e, e, 1)]
        gmsh.model.addPhysicalGroup(1, box(0, 0, 0, height), name="BD:HighTemp")
        gmsh.model.addPhysicalGroup(1, box(length, length, 0, height), name="BD:LowTemp")
        gmsh.model.addPhysicalGroup(1, box(0, length, 0, 0) + box(0, length, height, height), name="BD:Boundary")
        gmsh.model.addPhysicalGroup(2, [rect], name="M:Steel")
        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), lc)
        gmsh.model.mesh.generate(2)
        return Geometry.from_gmsh()
    finally:
        gmsh.finalize()


def main():
    mesh = geometry()
    element = H1Element(2, 3).compute_basis()
    dofs = DOFHandler(mesh)
    dofs.attach(element)

    mesh.set_material("Steel", Material(**{"lambda": 48.0, "c": 120.0}))
    heat = PhysicalProblem(element, mesh, has_stiffness=True, has_mass=True)
    heat.attach_dof_handler(dofs)
    heat.set_para_s("lambda")
    heat.set_para_m("c")
    heat.set_boundary_condition(Dirichlet(400, "HighTemp", mesh))
    dofs.generate_dofs()
    heat.assemble()

    u = heat.parabolic_solve(InitialCondition(280), 100, 1.0, folder=HERE / "export" / "heat", file="step")
    x = mesh.co[:, 0]
    print(f"after 100 s: T(x=0.1) = {u[dofs.n2DOF[abs(x - 0.1) < 0.011, 0]].mean():.2f} K, "
          f"T(x=1) = {u[dofs.n2DOF[x > 0.999, 0]].mean():.2f} K")
    return heat


if __name__ == "__main__":
    main()
