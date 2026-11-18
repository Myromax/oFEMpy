"""Transient heat conduction with Robin boundaries in 3D, degree 2 (port of tempCube.m).

The 3D version of temp_square.py: a 10 x 10 x 10 cube, Robin conditions
du/dn + u = 370 / 450 on the faces x = -5 / x = 5.
"""

import gmsh

from ofempy import Geometry
from temp_square import run


def geometry(h=10.0, lc=0.5):
    """Cube [-h/2, h/2]^3 (tempCube.geo) with boundaries Left / Right."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        occ = gmsh.model.occ
        cube = occ.addBox(-h / 2, -h / 2, -h / 2, h, h, h)
        occ.synchronize()
        e = 1e-6
        face = lambda x: [t for _, t in gmsh.model.getEntitiesInBoundingBox(
            x - e, -h / 2 - e, -h / 2 - e, x + e, h / 2 + e, h / 2 + e, 2)]
        gmsh.model.addPhysicalGroup(3, [cube], name="M:Domain")
        gmsh.model.addPhysicalGroup(2, face(-h / 2), name="BD:Left")
        gmsh.model.addPhysicalGroup(2, face(h / 2), name="BD:Right")
        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), lc)
        gmsh.model.mesh.generate(3)
        return Geometry.from_gmsh()
    finally:
        gmsh.finalize()


def main():
    return run(geometry(), 2, "tempCube", method="cg")  # LU of the 54k DOF system: 40 s


if __name__ == "__main__":
    main()
