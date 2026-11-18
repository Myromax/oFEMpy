"""3D planar capacitor for several element degrees (port of CapacitorExample3d.m).

Two boxes with different permittivity, 0 V on the left and 5 V on the right
face.  The potential and the cell field E are exported for every degree.

MATLAB ran degrees 1 to 6 with backslash.  Here the systems are solved with
CG and smoothed aggregation AMG; degrees 1-4 take about a minute, degree 6
(360k DOFs) about 6 minutes and 11 GB:  python capacitor_3d.py 6
"""

import sys

from pathlib import Path

import gmsh

from ofempy import Dirichlet, DOFHandler, Geometry, H1Element, Material, PhysicalProblem

HERE = Path(__file__).resolve().parent


def geometry(width=0.02, height=0.01, depth=0.01):
    """Two boxes (geometry/planarCapacitor3D.geo); mesh size height/10."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        occ = gmsh.model.occ
        a = occ.addBox(0, 0, 0, width / 2, height, depth)
        b = occ.addBox(width / 2, 0, 0, width / 2, height, depth)
        occ.fragment([(3, a)], [(3, b)])
        occ.synchronize()
        e = 1e-6  # OpenCASCADE bounding boxes are enlarged by ~1e-7
        face = lambda x: [t for _, t in gmsh.model.getEntitiesInBoundingBox(x - e, -e, -e, x + e, height + e, depth + e, 2)]
        gmsh.model.addPhysicalGroup(3, [a], name="M:LeftCap")
        gmsh.model.addPhysicalGroup(3, [b], name="M:RightCap")
        gmsh.model.addPhysicalGroup(2, face(0), name="BD:LeftDirichlet")
        gmsh.model.addPhysicalGroup(2, face(width), name="BD:RightDirichlet")
        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), height / 10)
        gmsh.model.mesh.generate(3)
        return Geometry.from_gmsh()
    finally:
        gmsh.finalize()


def main(max_degree=4):
    mesh = geometry()
    for p in range(1, max_degree + 1):
        fe = H1Element(3, p).compute_basis()
        dofs = DOFHandler(mesh)
        dofs.attach(fe)
        for part in mesh.parts:
            part.material = None
        for b in mesh.bd:
            b.condition = None
        capacitor = PhysicalProblem(fe, mesh, has_stiffness=True)
        capacitor.attach_dof_handler(dofs)
        mesh.set_material("LeftCap", Material(epsilon=0.0005))
        mesh.set_material("RightCap", Material(epsilon=0.0001))
        capacitor.set_para_s("epsilon")
        capacitor.set_boundary_condition(Dirichlet(0, "LeftDirichlet", mesh))   # 0 V
        capacitor.set_boundary_condition(Dirichlet(5, "RightDirichlet", mesh))  # 5 V
        dofs.generate_dofs()
        capacitor.assemble()
        capacitor.solve(method="cg")
        E = -capacitor.grad_cell()
        capacitor.export_vtu(HERE / "export" / f"3DCapacitor{p}", "U", cell_data={"E": E})
        print(f"degree {p}: {dofs.Nd} DOFs, mean E_x left {E[mesh.parts[0].elements, 0].mean():.1f} V/m, "
              f"right {E[mesh.parts[1].elements, 0].mean():.1f} V/m")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
