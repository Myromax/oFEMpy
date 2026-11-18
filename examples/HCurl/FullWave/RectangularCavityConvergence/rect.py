"""Maxwell eigenvalues of a 3D PEC cavity (port of rect.m / rect.geo).

curl curl E = lambda E in the cube [-pi/2, pi/2]^3 with n x E = 0: the
eigenvalues are k^2 = m^2 + n^2 + p^2 = 2, 2, 2, 3, 3, 5 (x6), 6 (x6), 8, ...
"""

import gmsh
import numpy as np
import scipy.sparse as sps

from ofempy import DirichletEdge, DOFHandler, Geometry, HCurlElement, Material, PhysicalProblem
from ofempy.solvers import lobpcg_mod_proj

EXACT = np.array([2, 2, 2, 3, 3, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 8, 8, 8], dtype=float)


def geometry(h=1, lc=None):
    """The cube with mesh size pi/(2h) (or ``lc``), part Domain, boundary PEC."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        c = gmsh.model.occ.addBox(-np.pi / 2, -np.pi / 2, -np.pi / 2, np.pi, np.pi, np.pi)
        gmsh.model.occ.synchronize()
        gmsh.model.addPhysicalGroup(3, [c], name="M:Domain")
        gmsh.model.addPhysicalGroup(2, [t for _, t in gmsh.model.getEntities(2)], name="BD:PEC")
        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), lc if lc is not None else np.pi / (2 * h))
        gmsh.model.mesh.generate(3)
        return Geometry.from_gmsh()
    finally:
        gmsh.finalize()


def rect(mesh, order, nvec=20, nwanted=10, seed=0, verbose=False):
    """Eigenvalue errors and number of DOFs (rect.m); also returns the eigenvalues."""
    for b in mesh.bd:
        b.condition = None
    fe = HCurlElement(3, order).compute_basis()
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
                                 Y.T @ resonator.M @ Y, verbose=verbose)
    return l - EXACT[:nvec], dofs.Nd, l


if __name__ == "__main__":
    mesh = geometry(1)
    for p in (1, 2):
        err, nd, _ = rect(mesh, p)
        print(f"degree {p}, {nd} DOFs: errors of the first 10 eigenvalues {np.array2string(err[:10], precision=3)}")
