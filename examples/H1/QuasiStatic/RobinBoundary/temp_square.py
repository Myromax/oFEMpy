"""Transient heat conduction with Robin boundaries in 2D (port of tempSquare.m).

du/dt - laplace u = 0 in a 10 x 10 square, du/dn + u = 370 on the left
and du/dn + u = 450 on the right side, initial temperature 200; 100
implicit Euler steps of 1 s, written with the explicit loop of the MATLAB
example.  ``LUMPED = True`` gives the lumped boundary mass matrix that
oFEM's Robin.m used before it was fixed.
"""

from pathlib import Path

import gmsh
import numpy as np
import scipy.sparse.linalg as spla

from ofempy import DOFHandler, Geometry, H1Element, Material, PhysicalProblem, Robin
from ofempy.linalg import blas_threads
from ofempy.preconditioners import SmoothedAggregationAMG

HERE = Path(__file__).resolve().parent
LUMPED = False


def geometry(h=10.0, lc=0.1):
    """Square [-h/2, h/2]^2 (tempSquare.geo) with boundaries Left / Right."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        occ = gmsh.model.occ
        sq = occ.addRectangle(-h / 2, -h / 2, 0, h, h)
        occ.synchronize()
        e = 1e-6
        side = lambda x: [t for _, t in gmsh.model.getEntitiesInBoundingBox(x - e, -h / 2 - e, -e, x + e, h / 2 + e, e, 1)]
        gmsh.model.addPhysicalGroup(2, [sq], name="M:Domain")
        gmsh.model.addPhysicalGroup(1, side(-h / 2), name="BD:Left")
        gmsh.model.addPhysicalGroup(1, side(h / 2), name="BD:Right")
        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), lc)
        gmsh.model.mesh.generate(2)
        return Geometry.from_gmsh()
    finally:
        gmsh.finalize()


def run(mesh, degree, name, steps=100, dt=1.0, method="direct"):
    """``method``: "direct" (LU, as in MATLAB) or "cg" (CG with AMG, started from the last step)."""
    fe = H1Element(mesh.dim, degree).compute_basis()
    dofs = DOFHandler(mesh)
    dofs.attach(fe)
    dofs.generate_dofs()
    mesh.set_material("Domain", Material(stiff=1.0, mass=1.0))
    phys = PhysicalProblem(fe, mesh, has_stiffness=True, has_mass=True)
    phys.set_para_s("stiff")
    phys.set_para_m("mass")
    phys.set_boundary_condition(Robin(370, 1, 1, "Left", mesh, lumped=LUMPED))
    phys.set_boundary_condition(Robin(450, 1, 1, "Right", mesh, lumped=LUMPED))
    phys.attach_dof_handler(dofs)
    phys.assemble()

    S, M, b, MR = phys.S, phys.M, phys.b, phys.M_robin
    u = np.zeros(dofs.Nd)
    u[dofs.n2DOF[:, 0]] = 200.0  # constant initial value (vertex DOFs of the hierarchical basis)
    export = lambda i, u: phys.export_vtu(HERE / "export" / f"{name}{i}", "T", u)
    export(0, u)
    A = (S + M / dt + MR).tocsr()
    if method == "direct":
        lu = spla.splu(A.tocsc())
        solve = lambda rhs, x0: lu.solve(rhs)
    else:
        amg = SmoothedAggregationAMG(A).aslinearoperator()

        def solve(rhs, x0):
            with blas_threads():  # one BLAS thread: idle ones slow down the sparse kernels
                return spla.cg(A, rhs, x0=x0, rtol=1e-12, maxiter=1000, M=amg)[0]
    for i in range(1, steps + 1):
        u = solve(b + M / dt @ u, u)
        export(i, u)
    T = phys.vertex_values(u)
    print(f"{name}: T after {steps * dt:g} s in [{T.min():.2f}, {T.max():.2f}] (steady state 370 ... 450)")
    return u


def main():
    return run(geometry(), 1, "tempSquare")


if __name__ == "__main__":
    main()
