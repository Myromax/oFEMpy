"""Linear algebra helpers, AMG, Hiptmair-Xu, AdditiveJacobi, LOBPCG, absorbing / waveguide boundaries."""

import gmsh
import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from ofempy import (AbsorbingBoundaryCondition, DirichletEdge, DOFHandler, Geometry, H1Element, HCurlElement,
                    Material, PhysicalProblem, WaveguideInput)
from ofempy.linalg import SymmetricGaussSeidel, drop_zero_columns, real_matvec
from ofempy.preconditioners import AdditiveJacobi, HiptmairXu, SmoothedAggregationAMG
from ofempy.preconditioners.additive_jacobi import extract_blocks
from ofempy.preconditioners.amg import _aggregate_python, aggregate, strength
from ofempy.solvers import lobpcg_mod_proj


def _box(dim, h, size=1.0, origin=0.0):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        occ = gmsh.model.occ
        if dim == 2:
            occ.addRectangle(origin, origin, 0, size, size)
        else:
            occ.addBox(origin, origin, origin, size, size, size)
        occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.model.addPhysicalGroup(dim, [1], name="M:Domain")
        ents = gmsh.model.getEntities(dim - 1)
        gmsh.model.addPhysicalGroup(dim - 1, [t for _, t in ents], name="BD:PEC")
        top = [t for _, t in ents if abs(occ.getCenterOfMass(dim - 1, t)[dim - 1] - (origin + size)) < 1e-12]
        gmsh.model.addPhysicalGroup(dim - 1, top, name="BD:top")
        gmsh.model.mesh.generate(dim)
        return Geometry.from_gmsh()
    finally:
        gmsh.finalize()


_MESHES = {}


def mesh(dim, h, **kw):
    key = (dim, h) + tuple(sorted(kw.items()))
    if key not in _MESHES:
        _MESHES[key] = _box(dim, h, **kw)
    return _MESHES[key]


def hcurl_problem(g, p, bcs=("PEC",)):
    for b in g.bd:
        b.condition = None
    fe = HCurlElement(g.dim, p).compute_basis()
    dofs = DOFHandler(g)
    dofs.attach(fe)
    ph = PhysicalProblem(fe, g, True, True)
    ph.attach_dof_handler(dofs)
    g.set_material("Domain", Material(stiff=1.0, mass=1.0))
    ph.set_para_s("stiff")
    ph.set_para_m("mass")
    for name in bcs:
        ph.set_boundary_condition(DirichletEdge(0, name, g))
    dofs.generate_dofs()
    ph.assemble()
    return ph


def h1_matrix(g, p=1):
    fe = H1Element(g.dim, p).compute_basis()
    dofs = DOFHandler(g)
    dofs.attach(fe)
    ph = PhysicalProblem(fe, g, True, True)
    ph.attach_dof_handler(dofs)
    g.set_material("Domain", Material(stiff=1.0, mass=1.0))
    ph.set_para_s("stiff")
    ph.set_para_m("mass")
    dofs.generate_dofs()
    ph.assemble()
    return (ph.S + 1e-2 * ph.M).tocsr()


def pcg_iterations(A, b, M=None, tol=1e-8):
    it = [0]
    x, info = spla.cg(A, b, rtol=tol, maxiter=2000, M=M, callback=lambda _: it.__setitem__(0, it[0] + 1))
    assert info == 0
    assert np.linalg.norm(A @ x - b) <= 1.01 * tol * np.linalg.norm(b)
    return it[0]


# ------------------------------------------------------------ linalg
@pytest.mark.parametrize("storage", ["tril", "full", "tril-fallback"])
def test_symmetric_gauss_seidel(storage, monkeypatch):
    A = h1_matrix(mesh(2, 0.2))
    if storage == "tril-fallback":  # spsolve_triangular instead of SuperLU's private gstrs
        import ofempy.linalg

        monkeypatch.setattr(ofempy.linalg, "_GSTRS", None)
        storage = "tril"
    T = SymmetricGaussSeidel(A, storage)
    Ad = A.toarray()
    L, U = np.tril(Ad), np.triu(Ad)
    rng = np.random.default_rng(0)
    n = A.shape[0]
    for b in (rng.standard_normal(n), rng.standard_normal((n, 3)),
              rng.standard_normal(n) + 1j * rng.standard_normal(n),
              rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2))):
        x = rng.standard_normal(b.shape) + (1j * rng.standard_normal(b.shape) if np.iscomplexobj(b) else 0)
        b0, x0 = b.copy(), x.copy()
        np.testing.assert_allclose(T.forward(b), sla.solve_triangular(L, b, lower=True), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(T.backward(b), sla.solve_triangular(U, b, lower=False), rtol=1e-10, atol=1e-12)
        # sweeps from x: x + L^-1 (b - A x) and x + U^-1 (b - A x)
        np.testing.assert_allclose(T.forward(b, x), x + sla.solve_triangular(L, b - Ad @ x, lower=True),
                                   rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(T.backward(b, x), x + sla.solve_triangular(U, b - Ad @ x, lower=False),
                                   rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(T.matvec(b), Ad @ b, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(b, b0)  # inputs are not modified
        np.testing.assert_array_equal(x, x0)
    assert T.nnz == A.nnz
    # a matvec after a backward solve (spsolve_triangular zeroed the shared diagonal)
    T.backward(b)
    np.testing.assert_allclose(T.matvec(b), Ad @ b, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError):
        SymmetricGaussSeidel(A * 1j)
    with pytest.raises(ValueError):
        SymmetricGaussSeidel(A, "lower")
    if storage == "full":  # the given CSR matrix is used, not copied
        assert np.shares_memory(T.A.data, A.data)


def test_blas_threads(monkeypatch):
    from threadpoolctl import threadpool_info

    import ofempy.linalg as la
    from ofempy.problem import _amg_cg
    from ofempy.solvers import lobpcg as lobpcg_module

    blas = lambda: {i["num_threads"] for i in threadpool_info() if i["user_api"] == "blas"}
    before = blas()
    with la.blas_threads():
        assert blas() == {1}
        with la.blas_threads(None):  # no limit: unchanged
            assert blas() == {1}
    assert blas() == before
    # ofempy's own Krylov loops run with KRYLOV_BLAS_THREADS
    seen = []
    cg = spla.cg
    monkeypatch.setattr(spla, "cg", lambda *a, **kw: (seen.append(blas()), cg(*a, **kw))[1])
    A = h1_matrix(mesh(2, 0.2))
    b = np.ones(A.shape[0])
    np.testing.assert_allclose(A @ _amg_cg(A, 1e-10, 200)(b), b, atol=1e-8)
    monkeypatch.setattr(lobpcg_module, "_lobpcg_mod_proj", lambda *a: seen.append(blas()))
    lobpcg_module.lobpcg_mod_proj(None, None, None, 1, 1, 1e-8, None, None)
    assert seen == [{1}, {1}]
    monkeypatch.setattr(la, "KRYLOV_BLAS_THREADS", None)
    _amg_cg(A, 1e-10, 200)(b)
    assert seen[-1] == before


def test_real_matvec():
    A = h1_matrix(mesh(2, 0.3))
    rng = np.random.default_rng(3)
    for x in (rng.standard_normal(A.shape[0]) + 1j * rng.standard_normal(A.shape[0]),
              rng.standard_normal((A.shape[0], 2)) + 1j * rng.standard_normal((A.shape[0], 2)),
              rng.standard_normal(A.shape[0])):
        np.testing.assert_allclose(real_matvec(A, x), A.toarray() @ x, rtol=1e-12, atol=1e-12)
    B = A * (1 + 1j)
    np.testing.assert_allclose(real_matvec(B, x), B.toarray() @ x, rtol=1e-12, atol=1e-12)


def test_drop_zero_columns():
    P = sps.csr_array(np.array([[1.0, 0, 1e-12, 2], [0, 0, 0, 1]]))
    np.testing.assert_array_equal(drop_zero_columns(P).toarray(), [[1, 2], [0, 1]])


# --------------------------------------------------------------- AMG
def test_aggregation_matches_matlab_algorithm():
    A = h1_matrix(mesh(3, 0.2), 2)
    S = strength(A, 0.08)
    ref = _aggregate_python(S)
    np.testing.assert_array_equal(aggregate(A, 0.08), ref)


def test_aggregation_with_isolated_nodes():
    A = sps.csr_array(sps.block_diag([h1_matrix(mesh(2, 0.3)), sps.eye_array(3)]))
    agg = aggregate(A, 0.08)
    ref = _aggregate_python(strength(A, 0.08))
    # isolated nodes are left to the smoother (MATLAB: one-node aggregates) ...
    n = A.shape[0]
    np.testing.assert_array_equal(agg[n - 3:], -1)
    assert agg[: n - 3].min() == 0 and np.unique(agg[: n - 3]).size == agg[: n - 3].max() + 1
    # ... the other nodes have the aggregates of the MATLAB algorithm
    pairs = set(zip(agg[: n - 3], ref[: n - 3]))
    assert len(pairs) == len(set(agg[: n - 3])) == len(set(ref[: n - 3]))
    # the hierarchy works with isolated nodes
    amg = SmoothedAggregationAMG(A, max_coarse=20)
    assert len(amg.levels) >= 1
    b = np.random.default_rng(4).standard_normal(n)
    pcg_iterations(A, b, amg.aslinearoperator())


def test_aggregation_python_fallback(monkeypatch):
    """Without PyAMG the MATLAB algorithm is used, with the isolated nodes unaggregated."""
    import builtins

    A = sps.csr_array(sps.block_diag([h1_matrix(mesh(2, 0.3)), sps.eye_array(3)]))
    ref = aggregate(A, 0.08)
    real_import = builtins.__import__

    def no_pyamg(name, *args, **kw):
        if name.startswith("pyamg"):
            raise ImportError(name)
        return real_import(name, *args, **kw)

    monkeypatch.setattr(builtins, "__import__", no_pyamg)
    agg = aggregate(A, 0.08)
    np.testing.assert_array_equal(agg < 0, ref < 0)
    assert len(set(zip(agg, ref))) == len(set(ref))


@pytest.mark.parametrize("storage", ["tril", "full"])
def test_amg_complex_and_blocks(storage):
    A = h1_matrix(mesh(2, 0.1))
    amg = SmoothedAggregationAMG(A, max_coarse=50, storage=storage)
    rng = np.random.default_rng(5)
    x, y = rng.standard_normal((2, A.shape[0]))
    np.testing.assert_allclose(amg.apply(x + 1j * y), amg.apply(x) + 1j * amg.apply(y), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(amg.apply(np.column_stack([x, y])), np.column_stack([amg.apply(x), amg.apply(y)]),
                               rtol=1e-12, atol=1e-14)
    # both storages give the same V-cycle
    other = SmoothedAggregationAMG(A, max_coarse=50, storage="full" if storage == "tril" else "tril")
    np.testing.assert_allclose(other.apply(x), amg.apply(x), rtol=1e-10, atol=1e-12 * np.abs(amg.apply(x)).max())


@pytest.mark.parametrize("h", [0.15, 0.08])
def test_amg_pcg(h):
    A = h1_matrix(mesh(2, h))
    amg = SmoothedAggregationAMG(A, max_coarse=50)
    assert len(amg.levels) >= 1 and amg.complexity() > 1
    b = np.random.default_rng(1).standard_normal(A.shape[0])
    it = pcg_iterations(A, b, amg.aslinearoperator())
    assert it <= 15
    assert it < pcg_iterations(A, b) / 3
    # symmetric preconditioner
    x, y = np.random.default_rng(2).standard_normal((2, A.shape[0]))
    assert x @ amg.apply(y) == pytest.approx(y @ amg.apply(x), rel=1e-10)


def test_amg_improve_candidates():
    """Smoothed candidates help where constants are a poor near null space (coefficient jumps)."""
    A = h1_matrix(mesh(3, 0.2), 2)
    g = mesh(3, 0.2)
    rng = np.random.default_rng(7)
    s = sps.diags_array(10.0 ** rng.uniform(0, 2, A.shape[0]))  # S A S: a strongly varying scale
    As = (s @ A @ s).tocsr()
    b = As @ rng.standard_normal(A.shape[0])
    its = [pcg_iterations(As, b, SmoothedAggregationAMG(As, max_coarse=50, improve_candidates=k).aslinearoperator())
           for k in (0, 4)]
    assert its[1] < its[0]
    # 0 sweeps: the piecewise constant tentative prolongation of SmoothedAggregationAMG.m
    from ofempy.preconditioners.amg import spectral_radius

    amg = SmoothedAggregationAMG(A, max_coarse=50, improve_candidates=0)
    agg = aggregate(A, 0.08)
    rows = np.flatnonzero(agg >= 0)
    cnt = np.bincount(agg[rows])
    T = sps.csr_array((1 / np.sqrt(cnt[agg[rows]]), (rows, agg[rows])), shape=(A.shape[0], cnt.size))
    d = A.diagonal()
    omega = 4 / (3 * spectral_radius(A, d, np.random.default_rng(0)))
    P = T - omega * (sps.diags_array(1 / d) @ (A @ T))
    assert abs(amg.levels[0][1] - P).max() < 1e-12


# ------------------------------------------------- discrete gradient
@pytest.mark.parametrize("dim,p", [(2, 0), (2, 1), (2, 2), (2, 3), (3, 0), (3, 1), (3, 2), (3, 3)])
def test_ams_columns_are_gradients(dim, p):
    g = mesh(dim, 0.5 if dim == 3 else 0.3)
    ph = hcurl_problem(g, p)
    G = ph.element.ams(ph)
    assert G.shape == (ph.DOFs.Nd, g.Nco + ph.DOFs.Nd - g.Ned)
    # curl of a gradient vanishes: S G = 0, while M G does not
    SG = ph.S @ G
    assert abs(SG).max() < 1e-10 * abs(ph.S).max()
    assert abs(ph.M @ G).max() > 1e-3 * abs(ph.M).max()
    # number of gradient columns = dim of the H1 space of degree p+1 minus constants
    h1 = H1Element(dim, p + 1)
    n_h1 = g.Nco + g.Ned * h1.edgeDOFs + (g.Nfa * h1.faceDOFs if dim == 3 else 0) + g.Nint * h1.interiorDOFs
    assert np.count_nonzero(np.diff(sps.csc_array(G).indptr)) == n_h1
    # ams_dofs: the columns vanish on the Dirichlet boundary
    Gf = sps.csc_array(G)[:, ph.DOFs.ams_dofs(ph)]
    assert abs(Gf[ph.DOFs.fixedDOFs]).max() == 0 if ph.DOFs.fixedDOFs.size else True


# ---------------------------------------------------- Hiptmair-Xu
@pytest.mark.parametrize("h", [0.35, 0.18])
def test_hiptmair_xu(h):
    ph = hcurl_problem(mesh(3, h), 0)
    A = (ph.S + ph.M).tocsr()
    f = ph.DOFs.freeDOFs
    Af = A[f][:, f]
    b = Af @ np.random.default_rng(1).standard_normal(f.size)
    plain = pcg_iterations(Af, b)
    hx = HiptmairXu.from_problem(ph, A)
    it = pcg_iterations(Af, b, hx.aslinearoperator())
    assert it <= 13 and it < plain / 4
    hxa = HiptmairXu.from_problem(ph, A, cycle="additive")
    assert pcg_iterations(Af, b, hxa.aslinearoperator()) <= 30
    # symmetric, and complex residuals are handled by linearity
    x, y = np.random.default_rng(2).standard_normal((2, f.size))
    assert x @ hx.apply(y) == pytest.approx(y @ hx.apply(x), rel=1e-9)
    np.testing.assert_allclose(hx.apply(x + 1j * y), hx.apply(x) + 1j * hx.apply(y), rtol=1e-12, atol=1e-14)
    with pytest.raises(ValueError):
        HiptmairXu(Af * 1j, hx.G, hx.Pi)


def test_hiptmair_xu_higher_order_and_aux_solvers():
    ph = hcurl_problem(mesh(3, 0.4), 1)
    A = (ph.S + ph.M).tocsr()
    f = ph.DOFs.freeDOFs
    Af = A[f][:, f]
    b = Af @ np.random.default_rng(1).standard_normal(f.size)
    plain = pcg_iterations(Af, b)
    for aux in ("amg", "chol", "ict"):
        hx = HiptmairXu.from_problem(ph, A, aux_solver=aux)
        assert pcg_iterations(Af, b, hx.aslinearoperator()) < plain / 2


# ------------------------------------------------- AdditiveJacobi
def test_extract_blocks():
    ph = hcurl_problem(mesh(3, 0.5), 1)
    A = (ph.S + 2 * ph.M).tocsr()
    E = ph.DOFs.el2DOF
    B = extract_blocks(A, E, ph.DOFs.Nd)
    Ad = A.toarray()
    for e in (0, 7, E.shape[0] - 1):
        np.testing.assert_array_equal(B[e], Ad[np.ix_(E[e], E[e])])


def test_additive_jacobi():
    ph = hcurl_problem(mesh(3, 0.3), 0)
    A = (ph.S + ph.M).tocsr()
    f = ph.DOFs.freeDOFs
    Af = A[f][:, f]
    b = Af @ np.random.default_rng(1).standard_normal(f.size)
    aj = AdditiveJacobi(ph.DOFs, A)
    G = ph.element.ams(ph)
    aj.nodal_solve(G, G.T @ A @ G, f, ph.DOFs.ams_dofs(ph))
    it = pcg_iterations(Af, b, spla.LinearOperator(Af.shape, matvec=aj.preconditioner))
    assert it < pcg_iterations(Af, b) / 2
    # sweep mode: blocks of S + omega M equal those of the single matrix
    omega = 3.0
    sw = AdditiveJacobi(ph.DOFs, ph.S, ph.M)
    sw.set_frequency(omega)
    ref = AdditiveJacobi(ph.DOFs, (ph.S + omega * ph.M).tocsr())
    assert abs(sw.prec - ref.prec).max() < 1e-12 * abs(ref.prec).max()
    for solver in ("chol", "ict", "amg"):
        sw.gradient_correction(G, ph.M, f, ph.DOFs.ams_dofs(ph), solver=solver)
        rhs = np.random.default_rng(3).standard_normal(sw.G.shape[1])
        x = sw.gradient_solve(rhs)
        # L = 1j omega G^T M G
        np.testing.assert_allclose(1j * omega * (sw._Lmat @ x), rhs, rtol=0, atol=1e-8 * np.abs(rhs).max())
    with pytest.raises(RuntimeError):
        AdditiveJacobi(ph.DOFs, ph.S, ph.M).preconditioner(b)


def test_additive_jacobi_gradient_solve_high_contrast():
    """PCG with the non-symmetric ILU stagnated on G^T M G with a large conductivity contrast."""
    import warnings

    ph = hcurl_problem(mesh(3, 0.3), 0)
    g = ph.geometry
    x = g.co[g.el].mean(axis=1)[:, 0]
    g.set_material("Domain", Material(stiff=1.0, mass=np.where(x < 0.5, 5.8e7, 1.0)))
    ph.assemble()
    f = ph.DOFs.freeDOFs
    G = ph.element.ams(ph)
    aj = AdditiveJacobi(ph.DOFs, ph.S, ph.M)
    aj.gradient_correction(G, ph.M, f, ph.DOFs.ams_dofs(ph), solver="ict")
    aj.set_frequency(1.0)
    rhs = np.random.default_rng(3).standard_normal(aj.G.shape[1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x = aj.gradient_solve(rhs)
    np.testing.assert_allclose(1j * (aj._Lmat @ x), rhs, rtol=0, atol=1e-9 * np.abs(rhs).max())
    # the preconditioner takes complex residuals (real block inverses in sweep mode)
    r = np.random.default_rng(4).standard_normal((2, f.size))
    rc = r[0] + 1j * r[1]
    np.testing.assert_allclose(aj.preconditioner(rc), aj.preconditioner(r[0]) + 1j * aj.preconditioner(r[1]),
                               rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("storage", ["tril", "full"])
def test_hiptmair_xu_complex_residual(storage):
    ph = hcurl_problem(mesh(3, 0.4), 1)
    hx = HiptmairXu.from_problem(ph, (ph.S + ph.M).tocsr(), storage=storage)
    r = np.random.default_rng(6).standard_normal((2, hx.shape[0]))
    np.testing.assert_allclose(hx.apply(r[0] + 1j * r[1]), hx.apply(r[0]) + 1j * hx.apply(r[1]), rtol=1e-12,
                               atol=1e-14)
    ref = np.column_stack([hx.apply(r[0]), hx.apply(r[1])])
    np.testing.assert_allclose(hx.apply(r.T), ref, rtol=0, atol=1e-10 * np.abs(ref).max())
    other = HiptmairXu.from_problem(ph, (ph.S + ph.M).tocsr(), storage="full" if storage == "tril" else "tril")
    np.testing.assert_allclose(other.apply(r[0]), ref[:, 0], rtol=0, atol=1e-10 * np.abs(ref).max())


# ---------------------------------------------------------- LOBPCG
def test_lobpcg_maxwell_square():
    g = mesh(2, 0.3, size=np.pi)
    ph = hcurl_problem(g, 2)
    Y = sps.csc_array(ph.element.ams(ph))[:, ph.DOFs.ams_dofs(ph)]
    X0 = np.random.default_rng(0).standard_normal((ph.DOFs.Nd, 8))
    X, l, Wn, lh = lobpcg_mod_proj(X0, ph.S, ph.M, 5, 60, 1e-9, Y, ph.DOFs.freeDOFs, verbose=False)
    exact = np.array([1, 1, 2, 4, 4])
    np.testing.assert_allclose(l[:5], exact, rtol=2e-3)
    # agrees with the dense generalized eigenproblem (without the zero eigenvalues)
    f = ph.DOFs.freeDOFs
    ev = sla.eigh(ph.S[f][:, f].toarray(), ph.M[f][:, f].toarray(), eigvals_only=True)
    ev = ev[ev > 1e-6][:5]
    np.testing.assert_allclose(l[:5], ev, rtol=1e-8)
    # M-orthonormal, gradient free
    Mf = ph.M[f][:, f]
    np.testing.assert_allclose(X.T @ (Mf @ X), np.eye(X.shape[1]), atol=1e-8)
    assert Wn.shape[1] == 8 and Wn[-1, :5].max() < 1e-9


# ------------------------------------------- absorbing / waveguide
def whitney_coefficients(g, ph, u):
    """Whitney DOFs of the constant field u (the basis has c_e = -t_e . u)."""
    c = np.zeros(ph.DOFs.Nd, dtype=complex)
    t = g.co[g.ed[:, 1]] - g.co[g.ed[:, 0]]
    c[ph.DOFs.e2DOF[:, 0]] = -(t @ u)
    return c


@pytest.mark.parametrize("dim", [2, 3])
def test_absorbing_tangential_mass(dim):
    g = mesh(dim, 0.4)
    ph = hcurl_problem(g, 1, bcs=())
    u = np.eye(dim)[0]
    c = whitney_coefficients(g, ph, u)
    # int_{boundary} |n x u|^2 = perimeter / surface parallel to x: 2 (2D), 4 (3D)
    expected = 2.0 if dim == 2 else 4.0
    for factor in (1.0, 2.5j, lambda X: 1 + 0 * X[:, 0]):
        abc = AbsorbingBoundaryCondition("PEC", g, factor)
        M = abc.assemble_mass(ph)
        scale = factor if not callable(factor) else 1.0
        assert c @ (M @ c) == pytest.approx(expected * scale, rel=1e-10)
        assert abs(M - M.T).max() < 1e-12
    # in a problem: M_robin holds the term, no DOFs are fixed
    for b in g.bd:
        b.condition = None
    ph.set_boundary_condition(AbsorbingBoundaryCondition("PEC", g, 1j))
    ph.assemble()
    assert not ph.DOFs.fixed.any() and np.iscomplexobj(ph.M_robin.data)


def test_waveguide_input_constant_mode():
    g = mesh(3, 0.4)
    xs = np.linspace(-0.1, 1.1, 13)
    pts = np.array([(a, b) for a in xs for b in xs])
    u_in = np.tile([1.0, -2.0], (len(pts), 1))
    ph = hcurl_problem(g, 1, bcs=())
    wg = WaveguideInput(u_in.T, pts.T, "top", g)  # MATLAB layout 2 x Np
    ph.set_boundary_condition(wg)
    ph.assemble()
    ref = hcurl_problem(g, 1, bcs=())
    for b in g.bd:
        b.condition = None
    ref.set_boundary_condition(DirichletEdge(np.array([1.0, -2.0, 0.0]), "top", g))
    ref.assemble()
    np.testing.assert_array_equal(ph.DOFs.fixedDOFs, ref.DOFs.fixedDOFs)
    np.testing.assert_allclose(ph.u, ref.u, atol=1e-12)
    with pytest.raises(ValueError):
        WaveguideInput(u_in, pts, "PEC", mesh(2, 0.4))


def test_lobpcg_with_hiptmair_xu_preconditioner():
    g = mesh(3, 0.6, size=np.pi)
    ph = hcurl_problem(g, 1)
    Y = sps.csc_array(ph.element.ams(ph))[:, ph.DOFs.ams_dofs(ph)]
    hx = HiptmairXu.from_problem(ph, (ph.S + ph.M).tocsr())
    X0 = np.random.default_rng(0).standard_normal((ph.DOFs.Nd, 8))
    _, l_hx, _, _ = lobpcg_mod_proj(X0, ph.S, ph.M, 4, 200, 1e-8, Y, ph.DOFs.freeDOFs,
                                    preconditioner=hx.apply, verbose=False)
    _, l_ch, _, _ = lobpcg_mod_proj(X0, ph.S, ph.M, 4, 200, 1e-8, Y, ph.DOFs.freeDOFs, verbose=False)
    np.testing.assert_allclose(l_hx[:4], l_ch[:4], rtol=1e-6)


# ------------------------------------------------- device cycles (NumPy backend)
@pytest.mark.parametrize("smoother", ["l1jacobi", "chebyshev", "mcgs"])
def test_device_amg_numpy(smoother):
    from ofempy.gpu import DeviceAMG

    A = h1_matrix(mesh(2, 0.08))
    amg = DeviceAMG(SmoothedAggregationAMG(A, max_coarse=50), smoother, xp=np)
    rng = np.random.default_rng(8)
    x, y = rng.standard_normal((2, A.shape[0]))
    assert x @ amg.apply(y) == pytest.approx(y @ amg.apply(x), rel=1e-10)  # symmetric
    it = pcg_iterations(A, A @ x, spla.LinearOperator(A.shape, matvec=amg.apply))
    assert it < pcg_iterations(A, A @ x) / 3


@pytest.mark.parametrize("cycle", ["additive", "multiplicative"])
@pytest.mark.parametrize("smoother", ["l1jacobi", "chebyshev", "mcgs"])
def test_device_hiptmair_xu_numpy(smoother, cycle):
    from ofempy.gpu import DeviceHiptmairXu

    ph = hcurl_problem(mesh(3, 0.3), 0)
    A = (ph.S + ph.M).tocsr()
    f = ph.DOFs.freeDOFs
    Af = A[f][:, f]
    hx = DeviceHiptmairXu(HiptmairXu.from_problem(ph, A), smoother, cycle, xp=np)
    rng = np.random.default_rng(9)
    x, y = rng.standard_normal((2, f.size))
    assert x @ hx.apply(y) == pytest.approx(y @ hx.apply(x), rel=1e-9)  # symmetric
    b = Af @ x
    it = pcg_iterations(Af, b, spla.LinearOperator(Af.shape, matvec=hx.apply))
    assert it < pcg_iterations(Af, b) / 3
    np.testing.assert_allclose(hx.apply(x + 1j * y), hx.apply(x) + 1j * hx.apply(y), rtol=1e-12, atol=1e-14)


def test_color_rows():
    from ofempy.gpu import color_rows

    A = h1_matrix(mesh(3, 0.2), 2)
    c = color_rows(A)
    r, k = A.nonzero()
    off = r != k
    assert (c >= 0).all() and not np.any(c[r[off]] == c[k[off]])
