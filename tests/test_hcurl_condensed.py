"""H(curl) element with static condensation: same solution as HCurlElement on fewer global DOFs."""

import numpy as np
import pytest

from ofempy import (DirichletEdge, DOFHandler, Geometry, HCurlCondensedElement, HCurlElement, Material,
                    PhysicalProblem, VolumeForce, tools)
from test_vector_elements import _box, element


@pytest.fixture(scope="module")
def square():
    return _box(2, 0.3)


@pytest.fixture(scope="module")
def cube():
    # structured, coarse: the 3D direct solves of degree 3 stay fast
    mesh = Geometry.hypercube([0.0, 0.0, 0.0])
    mesh.uniform_refine()  # 48 tetrahedra
    return mesh


def _names(mesh):
    """Part and boundary name of the gmsh box ("Domain", "all") or the hypercube."""
    return mesh.parts[0].name, mesh.bd[0].name


def _data(dim):
    if dim == 2:
        g = lambda X: np.column_stack([np.sin(X[:, 1]), np.cos(X[:, 0])])
    else:
        g = lambda X: np.column_stack([np.sin(X[:, 1]), np.cos(X[:, 2]), X[:, 0] * X[:, 1]])
    f = lambda X: np.column_stack([np.exp(X[:, 0]) + X[:, 1] ** 2] + [X[:, 0] * X[:, 1]] * (dim - 1))
    return f, g


def _solve(mesh, fe, a, b, force, g, has_mass=True, chunk=None):
    for bd in mesh.bd:
        bd.condition = None
    for part in mesh.parts:
        part.material = part.force = None
    dofs = DOFHandler(mesh)
    dofs.attach(fe)
    phys = PhysicalProblem(fe, mesh, True, has_mass)
    phys.attach_dof_handler(dofs)
    if chunk is not None:
        phys.assembly_chunk = chunk
    part, boundary = _names(mesh)
    mesh.set_material(part, Material(a=a, b=b))
    phys.set_para_s("a")
    phys.set_para_m("b")
    phys.set_boundary_condition(DirichletEdge(g, boundary, mesh))
    if force is not None:
        VolumeForce(force, part, mesh)
    dofs.generate_dofs()
    phys.assemble()
    return phys


def _close(phys_ref, phys, lq, rtol):
    _, U0, C0 = phys_ref.element.evaluate(phys_ref, phys_ref.u, lq)
    _, U1, C1 = phys.element.evaluate(phys, phys.u, lq)
    assert np.abs(U1 - U0).max() < rtol * np.abs(U0).max()
    assert np.abs(C1 - C0).max() < rtol * np.abs(C0).max()


@pytest.mark.parametrize("dim,p", [(2, 0), (2, 1), (2, 2), (2, 3), (3, 1), (3, 3)])
def test_matches_full_element(square, cube, dim, p):
    mesh = square if dim == 2 else cube
    f, g = _data(dim)
    rng = np.random.default_rng(1)
    a = 1 + rng.random(mesh.Nint)  # per element
    b = lambda X: 1 + X[:, 0] ** 2  # function of space
    ref = _solve(mesh, element(HCurlElement, dim, p), a, b, f, g)
    ref.solve(ref.system_matrix())
    fe = element(HCurlCondensedElement, dim, p)
    lq = rng.dirichlet(np.ones(dim + 1), size=4)[:, 1:]
    for chunk in (None, 5):  # chunked assembly gives the same system
        sc = _solve(mesh, fe, a, b, f, g, chunk=chunk)
        assert sc.M is None
        assert sc.DOFs.Nd == ref.DOFs.Nd - mesh.Nint * fe.condensedDOFs
        assert sc.DOFs.el2DOF.shape == (mesh.Nint, fe.DOFsPerElement)
        assert fe.DOFsPerElement + fe.condensedDOFs == fe.elementDOFs == ref.element.DOFsPerElement
        sc.solve()
        _close(ref, sc, lq, 1e-8)
        # the skeleton DOFs are the same unknowns as in the full system
        n_skel = sc.DOFs.Nd
        assert np.abs(sc.u - ref.u[:n_skel]).max() < 1e-8 * np.abs(ref.u).max()
        # recovered interior coefficients equal the full solution's interior DOFs
        if fe.condensedDOFs:
            ui = fe.interior_values(sc, sc.u)
            np.testing.assert_allclose(ui, ref.u[ref.DOFs.i2DOF], atol=1e-8 * np.abs(ref.u).max())


def test_interior_count(square, cube):
    for dim, p, ni in [(2, 0, 0), (2, 1, 0), (2, 2, 3), (2, 3, 8), (3, 2, 0), (3, 3, 4)]:
        assert element(HCurlCondensedElement, dim, p).condensedDOFs == ni
        assert element(HCurlElement, dim, p).interiorDOFs == ni


def test_complex_mass_factor_and_tools(cube):
    """``S + 1j w M`` condensed equals the full complex solve; post-processing recovers the interior."""
    w = 3.0
    ref = _solve(cube, element(HCurlElement, 3, 3), 1.0, 2.0, np.array([1.0, 0.0, 0.0]), 0)
    ref.solve(ref.S + 1j * w * ref.M)
    fe = HCurlCondensedElement(3, 3, mass_factor=1j * w).compute_basis()
    sc = _solve(cube, fe, 1.0, 2.0, np.array([1.0, 0.0, 0.0]), 0)
    assert np.iscomplexobj(sc.S)
    sc.solve()
    assert np.iscomplexobj(sc.u)
    _close(ref, sc, np.array([[0.2, 0.3, 0.1], [0.25, 0.25, 0.25]]), 1e-8)
    _, U0 = tools.reconstruct(ref, ref.u, 2)
    _, U1 = tools.reconstruct(sc, sc.u, 2)
    assert np.abs(U1 - U0).max() < 1e-8 * np.abs(U0).max()


def test_mass_required_with_interior_gradients(square):
    _, g = _data(2)
    fe = element(HCurlCondensedElement, 2, 2)
    with pytest.raises(ValueError, match="mass"):
        _solve(square, fe, 1.0, 1.0, None, g, has_mass=False)
    # degree 1 has no interior functions: curl-curl alone is fine to assemble
    phys = _solve(square, element(HCurlCondensedElement, 2, 1), 1.0, 1.0, None, g, has_mass=False)
    assert phys.S.shape == (phys.DOFs.Nd, phys.DOFs.Nd)


# ------------------------------------------------- gradient-free parts
@pytest.fixture(scope="module")
def two_parts():
    """Unit cube: conductor [0.3, 0.7]^2 x [0, 1] through the full height, air around it."""
    import gmsh

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        occ = gmsh.model.occ
        a = occ.addBox(0, 0, 0, 1, 1, 1)
        c = occ.addBox(0.3, 0.3, 0, 0.4, 0.4, 1)
        occ.fragment([(3, a)], [(3, c)])
        occ.synchronize()
        vols = [t for _, t in gmsh.model.getEntities(3)]
        cond = [t for t in vols if abs(occ.getMass(3, t) - 0.16) < 1e-9]
        gmsh.model.addPhysicalGroup(3, cond, name="M:Cond")
        gmsh.model.addPhysicalGroup(3, [t for t in vols if t not in cond], name="M:Air")
        bnd = gmsh.model.getBoundary([(3, t) for t in vols], oriented=False)
        gmsh.model.addPhysicalGroup(2, sorted({t for _, t in bnd}), name="BD:outer")
        gmsh.option.setNumber("Mesh.MeshSizeMax", 0.6)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)  # coarse: about 660 tetrahedra
        gmsh.model.mesh.generate(3)
        return Geometry.from_gmsh()
    finally:
        gmsh.finalize()


def _two_part_problem(mesh, fe, sigma_cond, sigma_air, has_mass):
    for bd in mesh.bd:
        bd.condition = None
    for part in mesh.parts:
        part.material = part.force = None
    dofs = DOFHandler(mesh)
    dofs.attach(fe)
    phys = PhysicalProblem(fe, mesh, True, has_mass)
    phys.attach_dof_handler(dofs)
    mesh.set_material("Cond", Material(nu=1.0, sigma=sigma_cond))
    mesh.set_material("Air", Material(nu=2.0, sigma=sigma_air))
    phys.set_para_s("nu")
    phys.set_para_m("sigma")
    phys.set_boundary_condition(DirichletEdge(0, "outer", mesh))
    # divergence free: the normal component jumps only on the PEC top and bottom
    VolumeForce(np.array([0.0, 0.0, 1.0]), "Cond", mesh)
    dofs.generate_dofs()
    phys.assemble()
    return phys


def _fields(phys, lq):
    _, A, B = phys.element.evaluate(phys, phys.u, lq)
    return A, B


LQ3 = np.array([[0.1, 0.2, 0.3], [0.25, 0.25, 0.25], [0.6, 0.1, 0.1]])


def test_nograds_magnetostatic(two_parts):
    """Curl-curl only, every part gradient free: same B as the full element, far fewer DOFs."""
    mesh = two_parts
    # reference: all functions, a tiny mass as gauge (condensed = full element, tested above)
    ref = _two_part_problem(mesh, element(HCurlCondensedElement, 3, 3), 1e-10, 1e-10, True)
    ref.solve()
    fe = HCurlCondensedElement(3, 3, nograds=("Air", "Cond")).compute_basis()
    sc = _two_part_problem(mesh, fe, 0.0, 0.0, False)
    sc.solve()
    # every higher edge and gradient face DOF is gone (fixed to 0; PEC sets 0 on the boundary too)
    dofs = sc.DOFs
    grad = np.union1d(dofs.e2DOF[:, 1:].ravel(), dofs.f2DOF[:, fe._face_grad].ravel())
    np.testing.assert_array_equal(sc.dropped_gradient_dofs, grad)
    assert dofs.fixed[grad].all() and not np.any(sc.u[grad])
    assert dofs.freeDOFs.size < 0.6 * ref.DOFs.freeDOFs.size
    _, B0 = _fields(ref, LQ3)
    _, B1 = _fields(sc, LQ3)
    assert np.abs(B1 - B0).max() < 1e-6 * np.abs(B0).max()
    # the interior gradient functions are not used
    ui = fe.interior_values(sc, sc.u)
    assert not np.any(ui[:, fe._interior_grad])


def test_nograds_eddy_current(two_parts):
    """Conductor with 1j w sigma keeps its gradients, air is gradient free: same B and A in the conductor."""
    mesh = two_parts
    w = 5.0
    ref = _two_part_problem(mesh, HCurlCondensedElement(3, 3, mass_factor=1j * w).compute_basis(), 1.0, 1e-10, True)
    ref.solve()
    fe = HCurlCondensedElement(3, 3, mass_factor=1j * w, nograds="Air").compute_basis()
    sc = _two_part_problem(mesh, fe, 1.0, 0.0, True)
    sc.solve()
    # DOFs of the conductor's elements are all kept
    cond = mesh.parts[mesh._part_index("Cond")].elements
    assert not np.isin(sc.dropped_gradient_dofs, sc.DOFs.el2DOF[cond]).any()
    A0, B0 = _fields(ref, LQ3)
    A1, B1 = _fields(sc, LQ3)
    assert np.abs(B1 - B0).max() < 1e-6 * np.abs(B0).max()
    assert np.abs(A1[cond] - A0[cond]).max() < 1e-5 * np.abs(A0[cond]).max()
    # recovery uses the data of sc's assembly, not the element's or mesh's current state
    fe.mass_factor = 2j * w
    mesh.set_material("Cond", Material(nu=7.0, sigma=3.0))
    A2, B2 = _fields(sc, LQ3)
    np.testing.assert_array_equal(A2, A1)
    np.testing.assert_array_equal(B2, B1)
    # a zero mass parameter without nograds: clear error instead of a LinAlgError
    with pytest.raises(ValueError, match="nograds"):
        _two_part_problem(mesh, HCurlCondensedElement(3, 3, mass_factor=1j * w).compute_basis(), 1.0, 0.0, True)
