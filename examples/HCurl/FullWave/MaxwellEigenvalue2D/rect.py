"""Maxwell eigenvalues of a 2D PEC resonator (port of rect.m / rect.geo).

curl curl E = lambda E in the square [-pi/2, pi/2]^2 with n x E = 0: the
eigenvalues are m^2 + n^2 = 1, 1, 2, 4, 4, 5, 5, 8, ...  Solved with LOBPCG
and the gradients projected out.
"""

import gmsh
import numpy as np
import scipy.sparse as sps

from ofempy import DirichletEdge, DOFHandler, Geometry, HCurlElement, Material, PhysicalProblem
from ofempy.solvers import lobpcg_mod_proj

EXACT = np.array([1, 1, 2, 4, 4, 5, 5, 8, 9, 9, 10, 10, 13, 13], dtype=float)


def geometry(h=1):
    """The square with mesh size pi/(4h), part Domain, boundary PEC."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        sq = gmsh.model.occ.addRectangle(-np.pi / 2, -np.pi / 2, 0, np.pi, np.pi)
        gmsh.model.occ.synchronize()
        gmsh.model.addPhysicalGroup(2, [sq], name="M:Domain")
        gmsh.model.addPhysicalGroup(1, [t for _, t in gmsh.model.getEntities(1)], name="BD:PEC")
        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), np.pi / (4 * h))
        gmsh.model.mesh.generate(2)
        return Geometry.from_gmsh()
    finally:
        gmsh.finalize()


def rect(mesh, order, nvec=14, nwanted=7, seed=0):
    """Errors of the first ``nvec`` eigenvalues and the number of DOFs (rect.m)."""
    for b in mesh.bd:
        b.condition = None
    fe = HCurlElement(2, order).compute_basis()
    dofs = DOFHandler(mesh)
    dofs.attach(fe)
    mesh.set_material("Domain", Material(stiff=1.0, mass=1.0))
    resonator = PhysicalProblem(fe, mesh, has_stiffness=True, has_mass=True)
    resonator.set_para_s("stiff")
    resonator.set_para_m("mass")
    resonator.set_boundary_condition(DirichletEdge(0, "PEC", mesh))
    resonator.attach_dof_handler(dofs)
    dofs.generate_dofs()
    resonator.assemble()

    Y = sps.csc_array(fe.ams(resonator))[:, dofs.ams_dofs(resonator)]
    X = np.random.default_rng(seed).standard_normal((dofs.Nd, nvec))
    _, l, _, _ = lobpcg_mod_proj(X, resonator.S, resonator.M, nwanted, 50, 1e-9, Y, dofs.freeDOFs,
                                 Y.T @ resonator.M @ Y, verbose=False)
    return l - EXACT[:nvec], dofs.Nd


if __name__ == "__main__":
    # h = 3 (about the resolution of oFEM's rect.msh); on the h = 1 mesh the
    # 14 search vectors exceed the 41 non-gradient DOFs of degree 0 and
    # LOBPCG returns spurious zero eigenvalues (also in MATLAB)
    mesh = geometry(3)
    for p in (0, 1, 2):
        err, nd = rect(mesh, p)
        print(f"degree {p}, {nd} DOFs: errors of the first 7 eigenvalues {np.array2string(err[:7], precision=2)}")
