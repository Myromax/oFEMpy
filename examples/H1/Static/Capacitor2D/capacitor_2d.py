"""2D capacitor with two dielectrics (port of CapacitorExample2d.m).

Two plates at x = 0 (0 V) and x = width (5 V), paper in the left and glass
in the right half.  The mesh is built with the gmsh Python API (the
geometry of geometry/2dCapacitorExample.geo).
"""

from pathlib import Path

import gmsh

from ofempy import Dirichlet, DOFHandler, Geometry, H1Element, Material, PhysicalProblem

HERE = Path(__file__).resolve().parent


def geometry(width=0.04, height=0.04, lc=0.001):
    """Two rectangles side by side; parts Paper / Glas, boundaries left / right."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        occ = gmsh.model.occ
        paper = occ.addRectangle(0, 0, 0, width / 2, height)
        glas = occ.addRectangle(width / 2, 0, 0, width / 2, height)
        occ.fragment([(2, paper)], [(2, glas)])
        occ.synchronize()
        e = 1e-6  # OpenCASCADE bounding boxes are enlarged by ~1e-7
        curves = lambda x: [t for _, t in gmsh.model.getEntitiesInBoundingBox(x - e, -e, -e, x + e, height + e, e, 1)]
        gmsh.model.addPhysicalGroup(1, curves(0), name="BD:left")
        gmsh.model.addPhysicalGroup(1, curves(width), name="BD:right")
        gmsh.model.addPhysicalGroup(2, [paper], name="M:Paper")
        gmsh.model.addPhysicalGroup(2, [glas], name="M:Glas")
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

    capacitor = PhysicalProblem(element, mesh, has_stiffness=True)
    capacitor.attach_dof_handler(dofs)
    mesh.set_material("Paper", Material(epsilon=0.0001))
    mesh.set_material("Glas", Material(epsilon=0.0005))
    capacitor.set_para_s("epsilon")

    capacitor.set_boundary_condition(Dirichlet(0, "left", mesh))   # 0 V on the left plate
    capacitor.set_boundary_condition(Dirichlet(5, "right", mesh))  # 5 V on the right plate
    dofs.generate_dofs()

    capacitor.assemble()
    capacitor.solve()
    out = capacitor.export_vtu(HERE / "export" / "2dCapacitor", "U")
    print(f"{mesh.Nint} triangles, potential in [{capacitor.u.min():.3f}, {capacitor.u.max():.3f}] V -> {out}")
    return capacitor


if __name__ == "__main__":
    main()
