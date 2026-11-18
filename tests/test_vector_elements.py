"""H(curl) and H(div) elements: bases, conformity, assembly and trace conditions."""

from math import comb

import gmsh
import numpy as np
import pytest
import sympy as sp

from ofempy import (DirichletEdge, DOFHandler, Geometry, HCurlElement, HDivElement, Material, NormalTrace,
                    PhysicalProblem, VolumeForce)
from ofempy.assembly import points


def _box(dim, h):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        occ = gmsh.model.occ
        (occ.addRectangle(0, 0, 0, 1, 1) if dim == 2 else occ.addBox(0, 0, 0, 1, 1, 1))
        occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.model.addPhysicalGroup(dim, [1], name="M:Domain")
        gmsh.model.addPhysicalGroup(dim - 1, [t for _, t in gmsh.model.getEntities(dim - 1)], name="BD:all")
        gmsh.model.mesh.generate(dim)
        return Geometry.from_gmsh()
    finally:
        gmsh.finalize()


@pytest.fixture(scope="module")
def square():
    return _box(2, 0.3)


@pytest.fixture(scope="module")
def cube():
    return _box(3, 0.6)


ELEMENTS = {}


def element(cls, dim, p):
    key = (cls, dim, p)
    if key not in ELEMENTS:
        ELEMENTS[key] = cls(dim, p).compute_basis()
    return ELEMENTS[key]


def problem(mesh, fe, mat, mass=True):
    for b in mesh.bd:
        b.condition = None
    for part in mesh.parts:
        part.material = part.force = None
    dofs = DOFHandler(mesh)
    dofs.attach(fe)
    phys = PhysicalProblem(fe, mesh, True, mass)
    phys.attach_dof_handler(dofs)
    mesh.set_material("Domain", mat)
    phys.set_para_s("a")
    phys.set_para_m("b")
    dofs.generate_dofs()
    return phys


# ------------------------------------------------------------- bases
@pytest.mark.parametrize("cls", [HCurlElement, HDivElement])
@pytest.mark.parametrize("dim,p", [(d, p) for d in (2, 3) for p in range(4)])
def test_basis_spans_complete_space(cls, dim, p):
    fe = element(cls, dim, p)
    expected = dim * comb(p + dim, dim) if p > 0 else (3 if dim == 2 else (6 if cls is HCurlElement else 4))
    assert fe.DOFsPerElement == expected
    rng = np.random.default_rng(0)
    pts = rng.dirichlet(np.ones(dim + 1), size=3 * expected)[:, 1:]
    N = fe.N(pts)
    for r in range(2):
        assert np.linalg.matrix_rank(N[r].reshape(-1, expected)) == expected
    # the operator is the curl / div of the basis (finite differences)
    op = fe.curlN if cls is HCurlElement else fe.divN
    h, x0 = 1e-6, pts[:3] * 0.8 + 0.05
    J = np.stack([(fe.N(x0 + h * np.eye(dim)[i]) - fe.N(x0 - h * np.eye(dim)[i])) / (2 * h) for i in range(dim)],
                 axis=-1)  # (2, Nq, comp, Ns, d/dx_i)
    if cls is HDivElement:
        ref = sum(J[:, :, i, :, i] for i in range(dim))[:, :, None, :]
    elif dim == 2:
        ref = (J[:, :, 1, :, 0] - J[:, :, 0, :, 1])[:, :, None, :]
    else:
        ref = np.stack([J[:, :, 2, :, 1] - J[:, :, 1, :, 2], J[:, :, 0, :, 2] - J[:, :, 2, :, 0],
                        J[:, :, 1, :, 0] - J[:, :, 0, :, 1]], axis=2)
    np.testing.assert_allclose(op(x0), ref, atol=1e-6)


# -------------------------------------------------------- conformity
def interior_entities(mesh):
    """Interior edges (2D) / faces (3D) with the two adjacent elements and local indices."""
    el2x = mesh.el2ed if mesh.dim == 2 else mesh.el2fa
    flat = el2x.ravel()
    order = np.argsort(flat, kind="stable")
    ent = flat[order]
    first = np.flatnonzero(np.r_[True, ent[1:] != ent[:-1]])
    counts = np.diff(np.r_[first, ent.size])
    two = first[counts == 2]
    ea, eb = order[two] // el2x.shape[1], order[two + 1] // el2x.shape[1]
    return ent[two], ea, eb


def field(fe, mesh, dofs, c, elems, X):
    """Piola mapped field of the coefficients c in elements ``elems`` at points X (n, dim)."""
    g = mesh
    y = np.einsum("nji,nj->ni", g.DinvT[elems], X - g.co[g.el[elems, 0]])
    N = fe.N(y)  # (2, n, dim, Ns)
    N = N[g.refTet[elems], np.arange(len(elems))]
    ce = c[dofs.el2DOF[elems]]
    if isinstance(fe, HCurlElement):
        return np.einsum("nij,njs,ns->ni", g.DinvT[elems], N, ce)
    return np.einsum("nij,njs,ns->ni", g.Dk[elems], N, ce) / g.detD[elems][:, None]


@pytest.mark.parametrize("cls", [HCurlElement, HDivElement])
@pytest.mark.parametrize("dim,p", [(2, 0), (2, 1), (2, 3), (3, 0), (3, 1), (3, 2), (3, 3)])
def test_conformity(square, cube, cls, dim, p):
    mesh = square if dim == 2 else cube
    fe = element(cls, dim, p)
    dofs = DOFHandler(mesh)
    dofs.attach(fe)
    dofs.generate_dofs()
    c = np.random.default_rng(1).standard_normal(dofs.Nd)
    ent, ea, eb = interior_entities(mesh)
    verts = mesh.ed[ent] if dim == 2 else mesh.fa[ent]
    rng = np.random.default_rng(2)
    for _ in range(3):
        bary = rng.dirichlet(np.ones(dim))
        X = np.einsum("k,nkd->nd", bary, mesh.co[verts])
        A, B = field(fe, mesh, dofs, c, ea, X), field(fe, mesh, dofs, c, eb, X)
        t1 = mesh.co[verts[:, 1]] - mesh.co[verts[:, 0]]
        if dim == 2:
            n = np.column_stack([t1[:, 1], -t1[:, 0]])
        else:
            n = np.cross(t1, mesh.co[verts[:, 2]] - mesh.co[verts[:, 0]])
        n /= np.linalg.norm(n, axis=1)[:, None]
        jump = A - B
        if cls is HDivElement:
            res = np.einsum("nd,nd->n", jump, n)  # normal component continuous
        else:
            res = jump - np.einsum("nd,nd->n", jump, n)[:, None] * n  # tangential part continuous
        assert np.abs(res).max() < 1e-10 * max(1, np.abs(A).max())
        # and the other component is not trivially continuous
        other = jump - res[:, None] * n if cls is HDivElement else np.einsum("nd,nd->n", jump, n)
        assert np.abs(other).max() > 1e-6


# ---------------------------------------------- exact discrete solutions
def manufactured(cls, dim, p):
    """Polynomial field of degree p in the element space and f = (curl curl | -grad div) u + u."""
    X = sp.symbols("x0:%d" % dim)
    hi = int(p >= 2)  # terms of degree p >= 2
    if dim == 2:
        x, y = X
        if p == 0:  # Whitney: constant + a * (-y, x)
            U = sp.Matrix([1 - y, 2 + x])
        else:
            U = sp.Matrix([x - 2 * y + hi * (y ** p + x * y ** (p - 1)), 3 * x - y + 1 + hi * x ** p])
    else:
        x, y, z = X
        if p == 0:  # Whitney: constant + a x X
            U = sp.Matrix([1 - y, 2 + x - z, 3 + y])
        else:
            U = sp.Matrix([1 - 2 * y + z + hi * y * z ** (p - 1), x - z + hi * x ** p,
                           3 * y + x + hi * x * y ** (p - 1)])
    if p == 0 and cls is HDivElement:  # Raviart-Thomas: constant + a * x
        U = sp.Matrix([1 + X[i] for i in range(dim)])
    if cls is HCurlElement:
        if dim == 2:
            c = sp.diff(U[1], X[0]) - sp.diff(U[0], X[1])
            op = sp.Matrix([sp.diff(c, X[1]), -sp.diff(c, X[0])])
        else:
            curl = lambda F: sp.Matrix([sp.diff(F[2], X[1]) - sp.diff(F[1], X[2]),
                                        sp.diff(F[0], X[2]) - sp.diff(F[2], X[0]),
                                        sp.diff(F[1], X[0]) - sp.diff(F[0], X[1])])
            op = curl(curl(U))
    else:
        d = sum(sp.diff(U[i], X[i]) for i in range(dim))
        op = -sp.Matrix([sp.diff(d, xi) for xi in X])
    f = op + U
    fu = sp.lambdify(X, list(U), "numpy")
    ff = sp.lambdify(X, list(f), "numpy")
    wrap = lambda F: (lambda P: np.column_stack([np.broadcast_to(np.asarray(c, float), P.shape[0])
                                                 for c in F(*P.T)]))
    return wrap(fu), wrap(ff)


@pytest.mark.parametrize("cls", [HCurlElement, HDivElement])
@pytest.mark.parametrize("dim,p", [(2, 0), (2, 1), (2, 2), (3, 0), (3, 1), (3, 2)])
def test_exact_solution(square, cube, cls, dim, p):
    mesh = square if dim == 2 else cube
    fe = element(cls, dim, p)
    phys = problem(mesh, fe, Material(a=1.0, b=1.0))
    ue, f = manufactured(cls, dim, p)
    if cls is HCurlElement:
        phys.set_boundary_condition(DirichletEdge(ue, "all", mesh))
    else:
        phys.set_boundary_condition(NormalTrace("all", mesh, lambda X, n: np.einsum("nd,nd->n", ue(X), n)))
    VolumeForce(f, "Domain", mesh)
    phys.assemble()
    phys.solve(phys.system_matrix())
    rng = np.random.default_rng(3)
    lq = rng.dirichlet(np.ones(dim + 1), size=4)[:, 1:]
    X, U, _ = fe.evaluate(phys, phys.u, lq)
    ref = ue(X.reshape(-1, dim)).reshape(U.shape)
    # solver rounding only; a field outside the space gives errors ~1e-3
    assert np.abs(U - ref).max() < 1e-9 * np.abs(ref).max()


def test_dirichlet_edge_constant_and_zero(cube):
    fe = element(HCurlElement, 3, 2)
    phys = problem(cube, fe, Material(a=1.0, b=1.0))
    bc = DirichletEdge(np.array([1.0, -2.0, 0.5]), "all", cube)
    phys.set_boundary_condition(bc)
    phys.assemble()
    fixed = phys.DOFs.fixedDOFs
    expected = np.union1d(phys.DOFs.e2DOF[bc.edges].ravel(), phys.DOFs.f2DOF[bc.faces].ravel())
    np.testing.assert_array_equal(fixed, expected)
    # a constant field is represented by the Whitney DOFs alone
    whitney = phys.DOFs.e2DOF[bc.edges, 0]
    t = cube.co[cube.ed[bc.edges, 1]] - cube.co[cube.ed[bc.edges, 0]]
    np.testing.assert_allclose(phys.u[whitney], -(t @ np.array([1.0, -2.0, 0.5])), atol=1e-12)
    others = np.setdiff1d(fixed, whitney)
    assert np.abs(phys.u[others]).max() < 1e-12
    with pytest.raises(ValueError):
        DirichletEdge(1.0, "all", cube)
    zero = problem(cube, fe, Material(a=1.0, b=1.0))
    zero.set_boundary_condition(DirichletEdge(0, "all", cube))
    zero.assemble()
    assert not np.any(zero.u) and zero.DOFs.fixed.sum() == fixed.size


def _cube_two_sides():
    """Unit cube with BD:bottom (z = 0), BD:side (x = 0), sharing an edge, and BD:both (their union)."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        occ = gmsh.model.occ
        occ.addBox(0, 0, 0, 1, 1, 1)
        occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", 0.5)
        gmsh.model.addPhysicalGroup(3, [1], name="M:Domain")
        com = {t: np.array(occ.getCenterOfMass(2, t)) for _, t in gmsh.model.getEntities(2)}
        bottom = [t for t, c in com.items() if abs(c[2]) < 1e-12]
        side = [t for t, c in com.items() if abs(c[0]) < 1e-12]
        gmsh.model.addPhysicalGroup(2, bottom, name="BD:bottom")
        gmsh.model.addPhysicalGroup(2, side, name="BD:side")
        gmsh.model.addPhysicalGroup(2, bottom + side, name="BD:both")
        gmsh.model.mesh.generate(3)
        return Geometry.from_gmsh()
    finally:
        gmsh.finalize()


@pytest.mark.parametrize("value", [np.array([1.0, -2.0, 0.5]), np.array([1j, 2.0, -1 + 1j])])
def test_dirichlet_edge_adjacent_boundaries(value):
    """Two trace conditions meeting along an edge: the shared DOFs are set once (not added twice)."""
    g = _cube_two_sides()
    fe = element(HCurlElement, 3, 2)
    ref = problem(g, fe, Material(a=1.0, b=1.0))
    ref.set_boundary_condition(DirichletEdge(value, "both", g))
    ref.assemble()
    phys = problem(g, fe, Material(a=1.0, b=1.0))
    phys.set_boundary_condition(DirichletEdge(value, "bottom", g))
    phys.set_boundary_condition(DirichletEdge(value, "side", g))
    with pytest.warns(UserWarning, match="share nodes or edges"):
        phys.assemble()
    np.testing.assert_array_equal(phys.DOFs.fixedDOFs, ref.DOFs.fixedDOFs)
    assert np.iscomplexobj(phys.u) == np.iscomplexobj(value)
    np.testing.assert_allclose(phys.u, ref.u, atol=1e-12)


def test_normal_trace_fixes_face_dofs(cube, square):
    for mesh in (square, cube):
        fe = element(HDivElement, mesh.dim, 1)
        phys = problem(mesh, fe, Material(a=1.0, b=1.0))
        bc = NormalTrace("all", mesh)
        phys.set_boundary_condition(bc)
        phys.assemble()
        table = phys.DOFs.e2DOF if mesh.dim == 2 else phys.DOFs.f2DOF
        ent = bc.edges if mesh.dim == 2 else bc.faces
        np.testing.assert_array_equal(phys.DOFs.fixedDOFs, np.sort(table[ent].ravel()))
        assert not np.any(phys.u)


# ------------------------------------------------ extra HCurl terms
def projected(phys, fe, fun):
    """L2 projection of ``fun`` onto the element space."""
    import scipy.sparse.linalg as spla

    b = fe.volume_force(phys, fun, np.arange(phys.geometry.Nint))
    return spla.spsolve(phys.M.tocsc(), b)


def test_derivative_force_and_velocity_term(cube):
    fe = element(HCurlElement, 3, 1)
    phys = problem(cube, fe, Material(a=1.0, b=1.0))
    phys.assemble()
    A = lambda X: np.column_stack([-X[:, 1], X[:, 0], np.zeros(len(X))]) / 2  # curl A = (0, 0, 1)
    c = projected(phys, fe, A)
    allel = np.arange(cube.Nint)
    # int f . curl A = f_z * volume
    F = fe.derivative_force(phys, np.array([0.3, -1.0, 2.0]), allel)
    assert F @ c == pytest.approx(2.0, rel=1e-10)
    # int A . (v x curl A) with v = (1, 0, 0): v x e_z = (0, -1, 0); int -x/2 = -1/4
    D = fe.assemble_velocity_term(phys, allel, 1.0, [1.0, 0.0, 0.0])
    assert c @ (D @ c) == pytest.approx(-0.25, rel=1e-10)
    X, curlA = fe.curl(phys, c)
    np.testing.assert_allclose(curlA[:, 0], np.broadcast_to([0, 0, 1], (cube.Nint, 3)), atol=1e-10)


def test_hcurl_2d_curl_and_derivative_force(square):
    fe = element(HCurlElement, 2, 1)
    phys = problem(square, fe, Material(a=1.0, b=1.0))
    phys.assemble()
    A = lambda X: np.column_stack([-X[:, 1], X[:, 0]]) / 2  # curl = 1
    c = projected(phys, fe, A)
    assert fe.derivative_force(phys, 3.0, np.arange(square.Nint)) @ c == pytest.approx(3.0, rel=1e-10)
    _, C = fe.curl(phys, c)
    np.testing.assert_allclose(C, 1, atol=1e-10)


def test_material_variants_vector(cube):
    for cls in (HCurlElement, HDivElement):
        fe = element(cls, 3, 1)
        n = cube.Nint
        ref = problem(cube, fe, Material(a=2.0, b=3.0))
        ref.assemble()
        tens = 3.0 * np.eye(3)
        for b in (tens, np.broadcast_to(tens, (n, 3, 3)).copy(), lambda X: np.full(len(X), 3.0)):
            ph = problem(cube, fe, Material(a=lambda X: np.full(len(X), 2.0), b=b))
            ph.assemble()
            assert abs(ph.M - ref.M).max() < 1e-12 * abs(ref.M).max()
            assert abs(ph.S - ref.S).max() < 1e-12 * abs(ref.S).max()
