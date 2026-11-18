"""Channel with a cylinder (channel.geo) and the mixed Darcy helpers shared by the HDiv examples."""

import gmsh
import numpy as np
import scipy.sparse as sps

from ofempy import Geometry
from ofempy.quadrature import gauss_simplex

L, H, R = 2.2, 0.41, 0.05   # channel length, height, cylinder radius


def channel(h=1, xc=0.2, yc=0.2):
    """Channel [0, L] x [0, H] minus the disk at (xc, yc); mesh size 0.04/h, refined at the cylinder."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        occ = gmsh.model.occ
        rect = occ.addRectangle(0, 0, 0, L, H)
        disk = occ.addDisk(xc, yc, 0, R, R)
        out, _ = occ.cut([(2, rect)], [(2, disk)])
        occ.synchronize()
        e = 1e-6
        box = lambda x0, y0, x1, y1: [t for _, t in gmsh.model.getEntitiesInBoundingBox(
            x0 - e, y0 - e, -e, x1 + e, y1 + e, e, 1)]
        cyl = box(xc - R, yc - R, xc + R, yc + R)
        gmsh.model.addPhysicalGroup(2, [t for _, t in out], name="M:Domain")
        gmsh.model.addPhysicalGroup(1, box(0, 0, 0, H), name="BD:Inlet")
        gmsh.model.addPhysicalGroup(1, box(L, 0, L, H), name="BD:Outlet")
        gmsh.model.addPhysicalGroup(1, box(0, 0, L, 0) + box(0, H, L, H), name="BD:Wall")
        gmsh.model.addPhysicalGroup(1, cyl, name="BD:Cylinder")
        lc = 0.04 / h
        f = gmsh.model.mesh.field
        f.add("Distance", 1)
        f.setNumbers(1, "CurvesList", cyl)
        f.setNumber(1, "Sampling", 200)
        f.add("Threshold", 2)
        f.setNumber(2, "InField", 1)
        f.setNumber(2, "SizeMin", lc / 5)
        f.setNumber(2, "SizeMax", lc)
        f.setNumber(2, "DistMin", R / 4)
        f.setNumber(2, "DistMax", 6 * R)
        f.setAsBackgroundMesh(2)
        for opt in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature"):
            gmsh.option.setNumber(f"Mesh.{opt}", 0)
        gmsh.model.mesh.generate(2)
        return Geometry.from_gmsh()
    finally:
        gmsh.finalize()


def exponents(k):
    """Exponents (a, b) of the monomials u^a v^b of degree <= k."""
    return np.array([(a, b) for a in range(k + 1) for b in range(k + 1 - a)], dtype=float)


def divergence_matrix(fe, phys, k):
    """B[i, j] = int q_i div(v_j), q_i the monomials of degree <= k in the reference
    coordinates of each element (discontinuous P_k pressure)."""
    g = phys.geometry
    E = exponents(k)
    nq = len(E)
    w, l = gauss_simplex(2, max(k + max(fe.degree - 1, 0), 1))
    D = fe.divN(l)[g.refTet][:, :, 0, :]                  # (Ne, Nq, Ns) reference divergence
    mq = np.prod(l[:, None, :] ** E[None], axis=2)        # (Nq, nq)
    Bl = np.einsum("q,qi,eqs->eis", w, mq, D) * np.sign(g.detD)[:, None, None]
    ne, ns = g.Nint, fe.DOFsPerElement
    rows = np.broadcast_to((np.arange(ne)[:, None] * nq + np.arange(nq))[:, :, None], Bl.shape)
    cols = np.broadcast_to(phys.DOFs.el2DOF[:, None, :], Bl.shape)
    return sps.csr_array((Bl.ravel(), (rows.ravel(), cols.ravel())), shape=(nq * ne, phys.DOFs.Nd))


def eval_pressure(p, k, l, ne):
    """Pressure (Ne, Np) at the reference points l (Np, 2)."""
    E = exponents(k)
    pe = p.reshape(ne, len(E))
    return pe @ np.prod(l[:, None, :] ** E[None], axis=2).T
