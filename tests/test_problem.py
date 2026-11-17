"""End-to-end H1 tests: DOFs, assembly, Dirichlet, volume force, solve, export."""

import gmsh
import meshio
import numpy as np
import pytest

from ofempy import (Dirichlet, DOFHandler, Geometry, H1Element, Material,
                    PhysicalProblem, VolumeForce)
from ofempy.elements.h1 import points


def _mesh(dim, h):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        occ = gmsh.model.occ
        if dim == 2:
            occ.addRectangle(0, 0, 0, 1, 1)
        else:
            occ.addBox(0, 0, 0, 1, 1, 1)
        occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.model.addPhysicalGroup(dim, [1], name="M:Domain")
        bnd = gmsh.model.getEntities(dim - 1)
        com = {t: np.array(occ.getCenterOfMass(dim - 1, t)) for _, t in bnd}
        gmsh.model.addPhysicalGroup(dim - 1, [t for _, t in bnd], name="BD:all")
        gmsh.model.addPhysicalGroup(dim - 1, [t for t, c in com.items() if abs(c[0]) < 1e-12], name="BD:x0")
        gmsh.model.addPhysicalGroup(dim - 1, [t for t, c in com.items() if abs(c[0] - 1) < 1e-12], name="BD:x1")
        gmsh.model.mesh.generate(dim)
        return Geometry.from_gmsh()
    finally:
        gmsh.finalize()


@pytest.fixture(scope="module")
def square():
    return _mesh(2, 0.25)


@pytest.fixture(scope="module")
def cube():
    return _mesh(3, 0.5)


def make_problem(mesh, degree, material, bcs, force=None, mass=False):
    for p in mesh.parts:
        p.force = None
        p.material = None
    for b in mesh.bd:
        b.condition = None
    fe = H1Element(mesh.dim, degree).compute_basis()
    dofs = DOFHandler(mesh)
    dofs.attach(fe)
    phys = PhysicalProblem(fe, mesh, True, mass)
    phys.attach_dof_handler(dofs)
    mesh.set_material("Domain", material)
    phys.set_para_s("kappa")
    phys.set_para_m("rho")
    for value, name in bcs:
        phys.set_boundary_condition(Dirichlet(value, name, mesh))
    if force is not None:
        VolumeForce(force, "Domain", mesh)
    dofs.generate_dofs()
    phys.assemble()
    return phys


def nodal_error(phys, exact):
    return np.abs(phys.vertex_values() - exact(phys.geometry.co)).max()


# ------------------------------------------------------------------ DOFs
@pytest.mark.parametrize("deg", [1, 2, 3, 4])
def test_dof_numbering(square, cube, deg):
    for mesh in (square, cube):
        fe = H1Element(mesh.dim, deg)
        dofs = DOFHandler(mesh)
        dofs.attach(fe)
        dofs.generate_dofs()
        assert dofs.el2DOF.shape == (mesh.Nint, fe.DOFsPerElement)
        n_expected = mesh.Nco + mesh.Ned * fe.edgeDOFs + mesh.Nfa * fe.faceDOFs * (mesh.dim == 3) \
            + mesh.Nint * fe.interiorDOFs
        assert dofs.Nd == n_expected
        # every DOF is used, vertex DOFs are the node numbers
        np.testing.assert_array_equal(np.unique(dofs.el2DOF), np.arange(dofs.Nd))
        np.testing.assert_array_equal(dofs.el2DOF[:, : mesh.dim + 1], mesh.el)
        if deg > 1:
            np.testing.assert_array_equal(dofs.e2DOF[:, 1:] - dofs.e2DOF[:, :-1], mesh.Ned)


# --------------------------------------------------------- exactness
@pytest.mark.parametrize("deg", [1, 2, 3])
def test_linear_solution_exact(square, deg):
    """u = 1 + 2x - y with Dirichlet data everywhere is reproduced exactly."""
    exact = lambda X: 1 + 2 * X[:, 0] - X[:, 1]
    phys = make_problem(square, deg, Material(kappa=3.0), [(exact, "all")])
    phys.solve()
    assert nodal_error(phys, exact) < 1e-12
    np.testing.assert_allclose(phys.grad_cell(), np.broadcast_to([2, -1], (square.Nint, 2)), atol=1e-11)


def test_polynomial_with_force_2d(square):
    """-div(k grad u) = f with u = x(1-x)y(1-y) in P4 is exact for degree 4."""
    k = 2.0
    exact = lambda X: X[:, 0] * (1 - X[:, 0]) * X[:, 1] * (1 - X[:, 1])
    f = lambda X: 2 * k * (X[:, 0] * (1 - X[:, 0]) + X[:, 1] * (1 - X[:, 1]))
    phys = make_problem(square, 4, Material(kappa=k), [(0.0, "all")], force=f)
    phys.solve()
    assert nodal_error(phys, exact) < 1e-12


@pytest.mark.parametrize("deg", [2, 3])
def test_polynomial_with_force_3d(cube, deg):
    """u = x(1-x), f = 2: Dirichlet on x=0,1, natural (zero flux) elsewhere."""
    exact = lambda X: X[:, 0] * (1 - X[:, 0])
    phys = make_problem(cube, deg, Material(kappa=1.0), [(0.0, "x0"), (0.0, "x1")], force=2.0)
    phys.solve()
    assert nodal_error(phys, exact) < 1e-12


def test_material_variants_agree(square):
    """Scalar, tensor, per element and function materials give the same S."""
    n = square.Nint
    ref = make_problem(square, 3, Material(kappa=2.5), []).S
    for mat in (2.5 * np.eye(2), np.full(n, 2.5), np.broadcast_to(2.5 * np.eye(2), (n, 2, 2)).copy(),
                lambda X: np.full(X.shape[0], 2.5), lambda X: np.broadcast_to(2.5 * np.eye(2), (X.shape[0], 2, 2))):
        S = make_problem(square, 3, Material(kappa=mat), []).S
        assert abs(S - ref).max() < 1e-12 * abs(ref).max()


def test_function_material_integrated(square):
    """S with kappa(x) = 1 + x applied to u = x gives int (1+x) dx = 3/2."""
    phys = make_problem(square, 2, Material(kappa=lambda X: 1 + X[:, 0]), [])
    u = np.zeros(phys.DOFs.Nd)
    u[phys.DOFs.n2DOF[:, 0]] = square.co[:, 0]
    assert u @ (phys.S @ u) == pytest.approx(1.5, rel=1e-12)


@pytest.mark.parametrize("deg", [1, 2, 3])
def test_mass_matrix(cube, deg):
    """1^T M 1 = rho * volume, and x^T M 1 = int rho x."""
    phys = make_problem(cube, deg, Material(kappa=1.0, rho=lambda X: 2 + X[:, 1]), [], mass=True)
    one = np.zeros(phys.DOFs.Nd)
    one[phys.DOFs.n2DOF[:, 0]] = 1
    x = np.zeros(phys.DOFs.Nd)
    x[phys.DOFs.n2DOF[:, 0]] = cube.co[:, 0]
    assert one @ (phys.M @ one) == pytest.approx(2.5, rel=1e-12)
    assert x @ (phys.M @ one) == pytest.approx(1.25, rel=1e-12)
    assert abs(phys.M - phys.M.T).max() < 1e-15
    # constant rho via reference tensors
    phys2 = make_problem(cube, deg, Material(kappa=1.0, rho=3.0), [], mass=True)
    assert one @ (phys2.M @ one) == pytest.approx(3.0, rel=1e-12)


def test_volume_force_variants(square):
    probs = [make_problem(square, 2, Material(kappa=1.0), [], force=f)
             for f in (1.5, np.full(square.Nint, 1.5), lambda X: np.full(X.shape[0], 1.5))]
    b = [p.b for p in probs]
    # the constant 1 has coefficient 1 at the vertex DOFs and 0 elsewhere
    assert b[0][probs[0].DOFs.n2DOF[:, 0]].sum() == pytest.approx(1.5, rel=1e-13)
    np.testing.assert_allclose(b[1], b[0], atol=1e-15)
    np.testing.assert_allclose(b[2], b[0], atol=1e-15)


# ------------------------------------------------------- boundaries
def test_dirichlet_dofs(square):
    phys = make_problem(square, 3, Material(kappa=1.0), [(5.0, "x1")])
    bc = square.bd[[b.name for b in square.bd].index("x1")].condition
    # nodes and edges of x = 1, and their DOFs are fixed
    np.testing.assert_allclose(square.co[bc.nodes, 0], 1)
    assert np.all(np.abs(square.co[square.ed[bc.edges]][..., 0] - 1) < 1e-14)
    fixed = phys.DOFs.fixedDOFs
    expected = np.union1d(phys.DOFs.n2DOF[bc.nodes].ravel(), phys.DOFs.e2DOF[bc.edges].ravel())
    np.testing.assert_array_equal(fixed, expected)
    np.testing.assert_allclose(phys.u[phys.DOFs.n2DOF[bc.nodes, 0]], 5)
    assert np.all(phys.u[phys.DOFs.e2DOF[bc.edges]] == 0)


def test_shared_dirichlet_nodes_counted_once(square):
    with pytest.warns(UserWarning, match="share nodes"):
        phys = make_problem(square, 1, Material(kappa=1.0), [(1.0, "all"), (5.0, "x1")])
    # the corners at x = 1 keep the value of the first boundary
    assert np.all(phys.u[phys.DOFs.fixedDOFs] == 1.0)


def test_chunked_assembly_matches(square):
    ref = make_problem(square, 2, Material(kappa=np.linspace(1, 2, square.Nint)), [])
    old = PhysicalProblem.assembly_chunk
    try:
        PhysicalProblem.assembly_chunk = 7
        chunked = make_problem(square, 2, Material(kappa=np.linspace(1, 2, square.Nint)), [])
    finally:
        PhysicalProblem.assembly_chunk = old
    assert abs(chunked.S - ref.S).max() < 1e-14
    assert chunked.S.indices.dtype == np.int32


def test_points_helper():
    elco = np.array([[[0.0, 0], [2, 0], [0, 4]]])
    np.testing.assert_allclose(points(elco, np.array([0.5, 0.25])), [[1.0, 1.0]])


# ------------------------------------------------------------ export
def test_export_vtu(square, tmp_path):
    exact = lambda X: X[:, 0] + X[:, 1]
    phys = make_problem(square, 2, Material(kappa=1.0), [(exact, "all")])
    phys.solve()
    path = phys.export_vtu(tmp_path / "out" / "square", "U", cell_data={"E": phys.grad_cell()})
    m = meshio.read(path)
    np.testing.assert_allclose(m.point_data["U"], exact(square.co), atol=1e-12)
    assert m.cell_data["E"][0].shape == (square.Nint, 3)
    np.testing.assert_array_equal(m.cell_data["part"][0], 1)
