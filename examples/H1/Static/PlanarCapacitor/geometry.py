"""Mesh of planarCapacitor.geo with the gmsh Python API (shared by the scripts here)."""

import gmsh

from ofempy import Geometry


def planar_capacitor(width=0.04, height=0.04, h=10):
    """Two rectangles [-w/2, 0] x [-h/2, h/2] (Paper) and [0, w/2] (Glas).

    Boundaries LeftPlate (x = -w/2) and RightPlate (x = w/2); mesh size
    height / h (the geo file used h = 10).
    """
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        occ = gmsh.model.occ
        paper = occ.addRectangle(-width / 2, -height / 2, 0, width / 2, height)
        glas = occ.addRectangle(0, -height / 2, 0, width / 2, height)
        occ.fragment([(2, paper)], [(2, glas)])
        occ.synchronize()
        e = 1e-6  # OpenCASCADE bounding boxes are enlarged by ~1e-7
        curves = lambda x: [t for _, t in gmsh.model.getEntitiesInBoundingBox(
            x - e, -height / 2 - e, -e, x + e, height / 2 + e, e, 1)]
        gmsh.model.addPhysicalGroup(1, curves(-width / 2), name="BD:LeftPlate")
        gmsh.model.addPhysicalGroup(1, curves(width / 2), name="BD:RightPlate")
        gmsh.model.addPhysicalGroup(2, [paper], name="M:Paper")
        gmsh.model.addPhysicalGroup(2, [glas], name="M:Glas")
        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), height / h)
        gmsh.model.mesh.generate(2)
        return Geometry.from_gmsh()
    finally:
        gmsh.finalize()
