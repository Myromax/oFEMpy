"""Neumann / Robin boundaries and implicit Euler time stepping."""

import gmsh
import numpy as np
import pytest

from ofempy import (Dirichlet, DOFHandler, Geometry, H1Element, InitialCondition, Material, Neumann,
                    PhysicalProblem, Robin, VolumeForce)


def _box(dim, h):
    """Unit square / cube with BD:x0 (x = 0), BD:rest (all other sides) and BD:x1."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        occ = gmsh.model.occ
        (occ.addRectangle(0, 0, 0, 1, 1) if dim == 2 else occ.addBox(0, 0, 0, 1, 1, 1))
        occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.model.addPhysicalGroup(dim, [1], name="M:Domain")
        com = {t: np.array(occ.getCenterOfMass(dim - 1, t)) for _, t in gmsh.model.getEntities(dim - 1)}
        x0 = [t for t, c in com.items() if abs(c[0]) < 1e-12]
        x1 = [t for t, c in com.items() if abs(c[0] - 1) < 1e-12]
        gmsh.model.addPhysicalGroup(dim - 1, x0, name="BD:x0")
        gmsh.model.addPhysicalGroup(dim - 1, [t for t in com if t not in x0], name="BD:rest")
        gmsh.model.addPhysicalGroup(dim - 1, x1, name="BD:x1")
        gmsh.model.mesh.generate(dim)
        return Geometry.from_gmsh()
    finally:
        gmsh.finalize()


@pytest.fixture(scope="module")
def square():
    return _box(2, 0.25)


@pytest.fixture(scope="module")
def cube():
    return _box(3, 0.5)


def setup(mesh, deg, mat, mass=False):
    for p in mesh.parts:
        p.material = p.force = None
    for b in mesh.bd:
        b.condition = None
    fe = H1Element(mesh.dim, deg).compute_basis()
    dofs = DOFHandler(mesh)
    dofs.attach(fe)
    phys = PhysicalProblem(fe, mesh, True, mass)
    phys.attach_dof_handler(dofs)
    mesh.set_material("Domain", mat)
    phys.set_para_s("k")
    phys.set_para_m("c")
    return phys


def finish(phys):
    phys.DOFs.generate_dofs()
    phys.assemble()
    return phys


def vertex_error(phys, exact):
    return np.abs(phys.vertex_values() - exact(phys.geometry.co)).max()


# u, grad u and -laplace u of the manufactured solutions
CASES = {
    (2, 2): (lambda X: X[:, 0] * X[:, 1] + X[:, 0] ** 2,
             lambda X: np.column_stack([X[:, 1] + 2 * X[:, 0], X[:, 0]]),
             lambda X: np.full(X.shape[0], -2.0)),
    (3, 2): (lambda X: X[:, 0] * X[:, 1] + X[:, 0] ** 2 + X[:, 2],
             lambda X: np.column_stack([X[:, 1] + 2 * X[:, 0], X[:, 0], np.ones(X.shape[0])]),
             lambda X: np.full(X.shape[0], -2.0)),
    (3, 3): (lambda X: X[:, 0] ** 3 + X[:, 0] * X[:, 1] * X[:, 2] + X[:, 1],
             lambda X: np.column_stack([3 * X[:, 0] ** 2 + X[:, 1] * X[:, 2],
                                        X[:, 0] * X[:, 2] + 1, X[:, 0] * X[:, 1]]),
             lambda X: -6 * X[:, 0]),
    (2, 4): (lambda X: X[:, 0] ** 3 * X[:, 1] + X[:, 0] * X[:, 1] ** 3,
             lambda X: np.column_stack([3 * X[:, 0] ** 2 * X[:, 1] + X[:, 1] ** 3,
                                        X[:, 0] ** 3 + 3 * X[:, 0] * X[:, 1] ** 2]),
             lambda X: -12 * X[:, 0] * X[:, 1]),
}
# every u is linear on x = 0, where the Dirichlet data is interpolated at
# the vertices only (as in MATLAB), so the discrete solution is exact


@pytest.mark.parametrize("dim,deg", list(CASES))
def test_neumann_exact(square, cube, dim, deg):
    mesh = square if dim == 2 else cube
    u, gu, f = CASES[(dim, deg)]
    k = 1.5
    phys = setup(mesh, deg, Material(k=k))
    phys.set_boundary_condition(Dirichlet(u, "x0", mesh))
    phys.set_boundary_condition(Neumann(lambda X, n: k * np.einsum("nd,nd->n", gu(X), n), "rest", mesh))
    VolumeForce(lambda X: k * f(X), "Domain", mesh)
    finish(phys).solve()
    assert vertex_error(phys, u) < 1e-11


@pytest.mark.parametrize("dim,deg", [(2, 2), (3, 2), (3, 3)])
def test_robin_exact(square, cube, dim, deg):
    mesh = square if dim == 2 else cube
    u, gu, f = CASES[(dim, deg)]
    k, beta = 2.0, 4.0
    alpha = lambda X: 1 + X[:, 1] ** 2
    g = lambda X, n: (k * np.einsum("nd,nd->n", gu(X), n) + alpha(X) * u(X)) / beta
    phys = setup(mesh, deg, Material(k=k))
    phys.set_boundary_condition(Dirichlet(u, "x0", mesh))
    phys.set_boundary_condition(Robin(g, alpha, beta, "rest", mesh))
    VolumeForce(lambda X: k * f(X), "Domain", mesh)
    finish(phys)
    phys.solve(phys.system_matrix())
    assert vertex_error(phys, u) < 1e-11


@pytest.mark.parametrize("deg", [1, 2, 3])
def test_robin_mass_and_load(square, cube, deg):
    for mesh, measure in ((square, 1.0), (cube, 1.0)):
        phys = setup(mesh, deg, Material(k=1.0))
        bc = Robin(7.0, 3.0, 2.0, "x1", mesh)
        phys.set_boundary_condition(bc)
        finish(phys)
        one = np.zeros(phys.DOFs.Nd)
        one[phys.DOFs.n2DOF[:, 0]] = 1
        x = np.zeros(phys.DOFs.Nd)
        x[phys.DOFs.n2DOF[:, 0]] = mesh.co[:, 1]
        # int_{x=1} alpha = 3, int alpha*y = 1.5, int beta*g = 14
        assert one @ (phys.M_robin @ one) == pytest.approx(3 * measure, rel=1e-12)
        assert x @ (phys.M_robin @ one) == pytest.approx(1.5 * measure, rel=1e-12)
        assert one @ phys.b == pytest.approx(14 * measure, rel=1e-12)
        assert abs(phys.M_robin - phys.M_robin.T).max() < 1e-15
        # function alpha: int_{x=1} (1 + y^2) = 4/3
        bcf = Robin(0.0, lambda X: 1 + X[:, 1] ** 2, 1.0, "x1", mesh)
        assert one @ (bcf.assemble_mass(phys) @ one) == pytest.approx(4 / 3, rel=1e-12)
        # all fluxes live on x = 1
        rows = np.unique(phys.M_robin.nonzero()[0])
        assert set(rows) <= set(phys.DOFs.entity_dofs(bc.nodes, bc.edges, bc.faces))


def test_normals_point_outwards(square, cube):
    for mesh in (square, cube):
        bc = Neumann(1.0, "rest", mesh)
        mid = mesh.co[bc.cells].mean(axis=1)
        # the domain is the unit box: outward means away from its centre
        assert np.all(np.einsum("fd,fd->f", bc.normalVector, mid - 0.5) > 0)
        assert np.allclose(np.linalg.norm(bc.normalVector, axis=1), 1)
        assert bc.meas.sum() == pytest.approx(3.0 if mesh.dim == 2 else 5.0)


def test_neumann_does_not_fix_dofs(square):
    phys = setup(square, 2, Material(k=1.0))
    phys.set_boundary_condition(Neumann(1.0, "rest", square))
    finish(phys)
    assert not phys.DOFs.fixed.any()


# ------------------------------------------------------- time stepping
def heat_problem(mesh, deg, robin=False, mass=True):
    phys = setup(mesh, deg, Material(k=2.0, c=3.0), mass=mass)
    phys.set_boundary_condition(Dirichlet(400.0, "x0", mesh))
    if robin:
        phys.set_boundary_condition(Robin(300.0, 0.5, 1.0, "x1", mesh))
    else:
        phys.set_boundary_condition(Neumann(5.0, "x1", mesh))
    return finish(phys)


@pytest.mark.parametrize("robin", [False, True])
def test_parabolic_matches_manual_loop(square, robin):
    phys = heat_problem(square, 2, robin)
    free, uD = phys.DOFs.freeDOFs, phys.u.copy()
    S, M, MR, b = phys.S, phys.M, phys.M_robin, phys.b.copy()
    steps = []
    u = phys.parabolic_solve(InitialCondition(280.0), 5, 0.1,
                             callback=lambda i, t, v: steps.append(v.copy()))
    assert len(steps) == 6
    # initial value: Dirichlet DOFs keep 400, free vertex DOFs 280, rest 0
    v0 = steps[0]
    vert = phys.DOFs.n2DOF[:, 0]
    fixed = phys.DOFs.fixed
    assert np.all(v0[vert[~fixed[vert]]] == 280) and np.all(v0[vert[fixed[vert]]] == 400)
    # reference: (S + M/dt + MR) u_new = b_nat + M/dt u_old on the free DOFs
    A = (S + M / 0.1 + (MR if MR is not None else 0 * S)).tocsr()
    K = phys.system_matrix()
    bnat = b + K @ uD
    ref = v0.copy()
    import scipy.sparse.linalg as spla
    for _ in range(5):
        rhs = bnat + M / 0.1 @ ref - A @ uD
        new = uD.copy()
        new[free] = spla.spsolve(A[free][:, free].tocsc(), rhs[free])
        ref = new
    # atol: degree 2 DOFs near zero differ by rounding (~1e-13 on Windows / x86-64)
    np.testing.assert_allclose(u, ref, rtol=1e-12, atol=1e-12 * np.abs(ref).max())


def test_direct_solves_limit_blas_threads(square, monkeypatch):
    """solve / parabolic_solve with method="direct" run SuperLU with DIRECT_BLAS_THREADS OpenBLAS threads;
    other BLAS libraries keep their threads."""
    import scipy.sparse.linalg as spla
    from threadpoolctl import threadpool_info

    import ofempy.linalg as la

    blas = lambda: {(i["internal_api"], i["num_threads"]) for i in threadpool_info() if i["user_api"] == "blas"}
    before = blas()
    limited = {(api, 1 if api == "openblas" else n) for api, n in before}
    seen = []
    spsolve, splu = spla.spsolve, spla.splu

    class LU:
        def __init__(self, A):
            seen.append(("splu", blas()))
            self.lu = splu(A)

        def solve(self, b):
            seen.append(("lu.solve", blas()))
            return self.lu.solve(b)

    monkeypatch.setattr(spla, "spsolve", lambda *a, **kw: (seen.append(("spsolve", blas())), spsolve(*a, **kw))[1])
    monkeypatch.setattr(spla, "splu", LU)
    phys = heat_problem(square, 2)
    phys.solve(phys.system_matrix())
    phys.parabolic_solve(InitialCondition(280.0), 2, 0.1)
    assert [s for s, _ in seen] == ["spsolve", "splu", "lu.solve", "lu.solve"]
    assert all(t == limited for _, t in seen)
    assert blas() == before
    monkeypatch.setattr(la, "DIRECT_BLAS_THREADS", None)
    seen.clear()
    phys.solve(phys.system_matrix())
    assert seen == [("spsolve", before)]


def test_parabolic_reaches_steady_state(square):
    phys = heat_problem(square, 2, robin=True)
    # stationary problem (S + M_robin) u = b, assembled without mass
    stat = heat_problem(square, 2, robin=True, mass=False)
    steady = stat.solve(stat.system_matrix())
    u = phys.parabolic_solve(280.0, 30, 1e3)
    np.testing.assert_allclose(u, steady, rtol=0, atol=1e-9 * np.abs(steady).max())


def test_parabolic_exports(square, tmp_path):
    phys = heat_problem(square, 1)
    phys.parabolic_solve(InitialCondition(280.0), 2, 1.0, folder=tmp_path / "heat", file="step")
    assert sorted(p.name for p in (tmp_path / "heat").iterdir()) == ["step0.vtu", "step1.vtu", "step2.vtu"]


def test_parabolic_needs_mass(square):
    phys = setup(square, 1, Material(k=1.0))
    finish(phys)
    with pytest.raises(RuntimeError, match="mass"):
        phys.parabolic_solve(0.0, 1, 1.0)


def test_robin_lumped(square):
    phys = setup(square, 1, Material(k=1.0))
    finish(phys)
    exact = Robin(0.0, 2.0, 1.0, "x1", square).assemble_mass(phys)
    lumped = Robin(0.0, 2.0, 1.0, "x1", square, lumped=True).assemble_mass(phys)
    assert abs(lumped - lumped.T).max() == 0 and lumped.nnz == len(np.unique(exact.nonzero()[0]))
    np.testing.assert_allclose(lumped.diagonal(), np.asarray(exact.sum(axis=1)).ravel(), rtol=1e-14)


def test_parabolic_cg_matches_direct(square):
    phys = heat_problem(square, 2, robin=True)
    ref = phys.parabolic_solve(280.0, 5, 0.1).copy()
    phys = heat_problem(square, 2, robin=True)
    u = phys.parabolic_solve(280.0, 5, 0.1, method="cg", tol=1e-13)
    np.testing.assert_allclose(u, ref, rtol=0, atol=1e-11 * np.abs(ref).max())
    with pytest.raises(ValueError, match="method"):
        phys.parabolic_solve(280.0, 1, 0.1, method="lu")


def test_complex_neumann_and_robin(square):
    phys = setup(square, 2, Material(k=1.0))
    phys.set_boundary_condition(Neumann(1.0, "rest", square))
    b1 = finish(phys).b.copy()
    for value in (1 + 2j, lambda X: (1 + 2j) * np.ones(X.shape[0])):
        phys = setup(square, 2, Material(k=1.0))
        phys.set_boundary_condition(Neumann(value, "rest", square))
        np.testing.assert_allclose(finish(phys).b, (1 + 2j) * b1, atol=1e-15)
    phys = setup(square, 2, Material(k=1.0))
    phys.set_boundary_condition(Robin(2j, 1.0, 1.0, "x1", square))
    phys.set_boundary_condition(Robin(2.0, 1.0, 1.0, "x0", square))
    finish(phys)
    assert np.iscomplexobj(phys.b) and set(phys.b_r) == {0, 2}
    # re-assembly with other conditions drops the old Robin parts
    square.bd[0].condition = None
    phys.set_boundary_condition(Dirichlet(1.0, "x0", square))
    phys.assemble()
    assert set(phys.b_r) == set(phys.M_robinPart) == {2}


def test_function_data_order_is_bounded():
    from ofempy.boundary.natural import _order

    f = lambda X: X[:, 0]
    assert _order(H1Element(3, 6), f, base=6) == 12  # triangle rules go up to 12
    assert _order(H1Element(2, 6), f, base=6) == 14  # Gauss-Legendre on edges
    assert _order(H1Element(3, 6), 1.0, base=6) == 6
    assert _order(H1Element(3, 6), f, base=6, order=5) == 5
