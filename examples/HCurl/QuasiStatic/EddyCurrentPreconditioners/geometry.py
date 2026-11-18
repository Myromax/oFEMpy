"""Meshes of cube.geo and wire.geo with the gmsh Python API."""

import gmsh
import numpy as np

from ofempy import Geometry


def cube(h=2):
    """Cube [-pi/2, pi/2]^3, mesh size pi/(2h), part Domain, boundary PEC."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        c = gmsh.model.occ.addBox(-np.pi / 2, -np.pi / 2, -np.pi / 2, np.pi, np.pi, np.pi)
        gmsh.model.occ.synchronize()
        gmsh.model.addPhysicalGroup(3, [c], name="M:Domain")
        gmsh.model.addPhysicalGroup(2, [t for _, t in gmsh.model.getEntities(2)], name="BD:PEC")
        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), np.pi / (2 * h))
        gmsh.model.mesh.generate(3)
        return Geometry.from_gmsh()
    finally:
        gmsh.finalize()


def wire(h=1, W=0.1, L=0.1, r=0.001):
    """Copper wire of radius r along z in an air box W x W x L, PEC on the outer box.

    Mesh size W/(6h), refined to r/(2h) at the wire (distance threshold field).
    """
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        occ = gmsh.model.occ
        box = occ.addBox(-W / 2, -W / 2, 0, W, W, L)
        cyl = occ.addCylinder(0, 0, 0, 0, 0, L, r)
        occ.fragment([(3, box)], [(3, cyl)])
        occ.synchronize()
        e = 1e-6
        wire_vols = [t for _, t in gmsh.model.getEntitiesInBoundingBox(-r - e, -r - e, -e, r + e, r + e, L + e, 3)]
        air_vols = [t for _, t in gmsh.model.getEntities(3) if t not in wire_vols]
        gmsh.model.addPhysicalGroup(3, wire_vols, name="M:Wire")
        gmsh.model.addPhysicalGroup(3, air_vols, name="M:Air")
        outer = gmsh.model.getBoundary([(3, t) for _, t in gmsh.model.getEntities(3)], combined=True, oriented=False)
        gmsh.model.addPhysicalGroup(2, [t for _, t in outer], name="BD:PEC")

        wire_surf = gmsh.model.getBoundary([(3, t) for t in wire_vols], combined=False, oriented=False)
        f = gmsh.model.mesh.field
        f.add("Distance", 1)
        f.setNumbers(1, "SurfacesList", [t for _, t in wire_surf])
        f.setNumber(1, "Sampling", 100)
        f.add("Threshold", 2)
        f.setNumber(2, "InField", 1)
        f.setNumber(2, "SizeMin", r / (2 * h))
        f.setNumber(2, "SizeMax", W / (6 * h))
        f.setNumber(2, "DistMin", r)
        f.setNumber(2, "DistMax", W / 4)
        f.setAsBackgroundMesh(2)
        for opt in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature"):
            gmsh.option.setNumber(f"Mesh.{opt}", 0)
        gmsh.model.mesh.generate(3)
        return Geometry.from_gmsh()
    finally:
        gmsh.finalize()
