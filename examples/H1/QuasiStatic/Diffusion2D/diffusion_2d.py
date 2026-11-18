"""Transient diffusion through a paper and a textile layer (port of Diffusion2d.m).

mass du/dt - div(stiff grad u) = 0 with 0 % concentration on the left
(LowCon) and 100 % on the right (HighCon), Neumann fluxes 20 (paper) and
9 (textile) on the bottom / top; 100 implicit Euler steps of 1 s.
"""

from pathlib import Path

import gmsh

from ofempy import (Dirichlet, DOFHandler, Geometry, H1Element, InitialCondition, Material, Neumann,
                    PhysicalProblem)

HERE = Path(__file__).resolve().parent


def geometry(L=1.0, H=0.1, lc=0.02):
    """Two stacked layers (Diffusion2d.geo)."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        occ = gmsh.model.occ
        paper = occ.addRectangle(0, 0, 0, L, H)
        textile = occ.addRectangle(0, H, 0, L, H)
        occ.fragment([(2, paper)], [(2, textile)])
        occ.synchronize()
        e = 1e-6
        box = lambda x0, y0, x1, y1: [t for _, t in gmsh.model.getEntitiesInBoundingBox(
            x0 - e, y0 - e, -e, x1 + e, y1 + e, e, 1)]
        gmsh.model.addPhysicalGroup(1, box(0, 0, 0, 2 * H), name="BD:LowCon")
        gmsh.model.addPhysicalGroup(1, box(L, 0, L, 2 * H), name="BD:HighCon")
        gmsh.model.addPhysicalGroup(1, box(0, 0, L, 0), name="BD:PaperBoundary")
        gmsh.model.addPhysicalGroup(1, box(0, 2 * H, L, 2 * H), name="BD:TextileBoundary")
        gmsh.model.addPhysicalGroup(2, [paper], name="M:Paper")
        gmsh.model.addPhysicalGroup(2, [textile], name="M:Textile")
        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), lc)
        gmsh.model.mesh.generate(2)
        return Geometry.from_gmsh()
    finally:
        gmsh.finalize()


def main():
    mesh = geometry()
    element = H1Element(2, 1).compute_basis()
    dofs = DOFHandler(mesh)
    dofs.attach(element)

    mesh.set_material("Paper", Material(stiff=200.0, mass=12.0))
    mesh.set_material("Textile", Material(stiff=1.0, mass=1.0))
    dif = PhysicalProblem(element, mesh, has_stiffness=True, has_mass=True)
    dif.attach_dof_handler(dofs)
    dif.set_para_s("stiff")
    dif.set_para_m("mass")
    dif.set_boundary_condition(Dirichlet(0, "LowCon", mesh))     # 0 % concentration
    dif.set_boundary_condition(Dirichlet(100, "HighCon", mesh))  # 100 % concentration
    dif.set_boundary_condition(Neumann(20, "PaperBoundary", mesh))
    dif.set_boundary_condition(Neumann(9, "TextileBoundary", mesh))
    dofs.generate_dofs()
    dif.assemble()

    u = dif.parabolic_solve(InitialCondition(0), 100, 1.0, folder=HERE / "export", file="time")
    for p in mesh.parts:
        nodes = mesh.el[p.elements].ravel()
        print(f"{p.name}: mean concentration after 100 s {u[nodes].mean():.2f} %")
    return dif


if __name__ == "__main__":
    main()
